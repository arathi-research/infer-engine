import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as g
from deep256_campaign_profile import Profile
import deep256_agent_clients as clients

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
try:
    import deep256_campaign_handoff as handoff
finally:
    sys.path.pop(0)


class Private(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root/'public-campaign-abc12DEF'
        self.folder.mkdir(mode=0o700)
        self.run = self.root/'public-19-01234abc'
        self.run.mkdir(mode=0o700)
        self.start = patch.object(g, 'clock', return_value=100)
        self.clock = self.start.start()
        self.addCleanup(self.start.stop)

    def lock(self, **kw):
        return g.locked(self.folder, self.root, 'boot', **kw)

    def test_strict_paths(self):
        g.private(self.run, self.root, 19)
        for issue in (-19, 0, 1, True, None):
            with self.assertRaises(RuntimeError):
                g.private(self.run, self.root, issue)
        link = self.root/'public-19-01234def'
        link.symlink_to(self.run)
        with self.assertRaises(RuntimeError):
            g.private(link, self.root, 19)
        with patch.object(os, 'getuid', return_value=0), self.assertRaises(RuntimeError):
            g.private(self.run, self.root, 19)
        self.run.chmod(0o750)
        with self.assertRaises(RuntimeError):
            g.private(self.run, self.root, 19)

    def test_exclusive_single_use_reconciliation(self):
        with self.lock(init=True) as ledger:
            with self.assertRaises(BlockingIOError), self.lock():
                self.fail('double reservation')
            ledger.reserve(19, 'duo', 'a'*64)
            self.clock.return_value += 95.25
            ledger.finish(True, 'rejected')
        with self.lock() as ledger:
            self.assertEqual(ledger.used, 95.25)
            for i, t in [(19, 'quad'), (20, 'duo')]:
                with self.assertRaises(RuntimeError):
                    ledger.reserve(i, t, 'c'*64)
            ledger.used = g.TOTAL - 599
            with self.assertRaises(RuntimeError):
                ledger.reserve(22, 'quad', 'd'*64)
        with self.assertRaises(RuntimeError), self.lock(init=True):
            self.fail('budget reset')
        with self.assertRaises(RuntimeError), g.locked(self.folder, self.root, 'other'):
            self.fail('boot drift')
        self.clock.return_value = 110
        with self.assertRaises(RuntimeError), self.lock():
            self.fail('clock rollback')
        self.clock.return_value = 100+g.LIFETIME-599
        with self.lock() as ledger, self.assertRaises(RuntimeError):
            ledger.reserve(22, 'quad', 'd'*64)

    def test_interruption_blocks_next_trial(self):
        with self.lock(init=True) as ledger:
            ledger.reserve(19, 'quad', 'b'*64)
        with self.assertRaisesRegex(RuntimeError, 'unresolved'), self.lock():
            self.fail('unresolved')

    def test_overrun_is_permanent(self):
        with self.lock(init=True) as ledger:
            ledger.reserve(19, 'quad', 'b'*64)
            self.clock.return_value += 600.01
            with self.assertRaisesRegex(RuntimeError, 'overrun'):
                ledger.finish(True, 'completed')
        with self.assertRaisesRegex(RuntimeError, 'overrun'), self.lock():
            self.fail('overrun ignored')

    def test_unsafe_return_is_permanent(self):
        with self.lock(init=True) as ledger:
            ledger.reserve(19, 'quad', 'b'*64)
            with self.assertRaises(RuntimeError):
                ledger.finish(False, 'unsafe')
        with self.assertRaises(RuntimeError), self.lock():
            self.fail('unknown return ignored')

    def stopped(self):
        with self.lock(init=True) as ledger:
            ledger.reserve(19, 'cuda-down', 'a'*64)
            self.clock.return_value += 70.34
            with self.assertRaisesRegex(RuntimeError, 'campaign stopped'):
                ledger.finish(True, 'unsafe')
        proof = patch.object(handoff, 'verify', return_value='b'*64)
        self.addCleanup(proof.stop)
        self.proof = proof.start()
        return hashlib.sha256((self.folder/'ledger.jsonl').read_bytes()).hexdigest()

    def test_review_charges_previous_window_once_and_preserves_its_expiry(self):
        sha = self.stopped()
        with self.lock(after_paging=sha, review=self.run) as ledger:
            self.assertAlmostEqual(ledger.used, 70.34)
            self.assertEqual(ledger.start, 100)
            for track in ('cuda-down', 'avx-prefetch'):
                with self.assertRaises(RuntimeError):
                    ledger.reserve(20, track, 'c'*64)
            with self.assertRaises(BlockingIOError), self.lock(after_paging=sha):
                self.fail('double lease')
        with self.lock(after_paging=sha) as ledger:
            ledger.reserve(20, 'effort', 'd'*64)
            self.clock.return_value += 42
            ledger.finish(True, 'rejected')
        with self.lock(after_paging=sha) as ledger:
            self.assertAlmostEqual(ledger.used, 112.34)
            self.assertEqual(ledger.issues, {19, 20})
            with self.assertRaises(RuntimeError):
                ledger.reserve(21, 'effort', 'e'*64)
            self.clock.return_value = 100+g.LIFETIME-599
            with self.assertRaises(RuntimeError):
                ledger.reserve(21, 'duo', 'e'*64)
        with self.assertRaisesRegex(RuntimeError, 'already opened'), self.lock(after_paging=sha, review=self.run):
            self.fail('opened a second remainder')
        with self.assertRaisesRegex(RuntimeError, 'campaign stopped'), self.lock():
            self.fail('unblocked original ledger')
        self.assertEqual(sha, hashlib.sha256((self.folder/'ledger.jsonl').read_bytes()).hexdigest())

    def test_review_refuses_unmatched_proof_and_unfinished_or_unsafe_successors(self):
        sha = self.stopped()
        with self.assertRaisesRegex(RuntimeError, 'digest'), self.lock(after_paging='f'*64, review=self.run):
            self.fail('reviewed unrelated ledger')
        self.proof.side_effect = RuntimeError('missing release proof')
        with self.assertRaisesRegex(RuntimeError, 'missing release'), self.lock(after_paging=sha, review=self.run):
            self.fail('accepted absent evidence')
        self.assertFalse((self.folder/'remainder.jsonl').exists())
        self.proof.side_effect = None
        with self.lock(after_paging=sha, review=self.run) as ledger:
            ledger.reserve(20, 'duo', 'c'*64)
        with self.assertRaisesRegex(RuntimeError, 'unresolved'), self.lock(after_paging=sha):
            self.fail('lost pending follow-on')
        self.proof.return_value = 'a'*64
        with self.assertRaisesRegex(RuntimeError, 'changed review'), self.lock(after_paging=sha):
            self.fail('changed input after review')

    def test_review_cannot_create_a_new_budget_or_recover_a_missing_journal(self):
        sha = self.stopped()
        with self.assertRaises(RuntimeError), self.lock(init=True, after_paging=sha):
            self.fail('accepted reset')
        with self.assertRaises(FileNotFoundError), self.lock(after_paging=sha):
            self.fail('implicitly opened without review')
        with self.lock(after_paging=sha, review=self.run) as ledger:
            ledger.reserve(20, 'effort', 'a'*64)
        (self.folder/'remainder.jsonl').unlink()
        with self.assertRaises(FileNotFoundError), self.lock(after_paging=sha):
            self.fail('discarded reservation')
        with self.assertRaisesRegex(RuntimeError, 'already opened'), self.lock(after_paging=sha, review=self.run):
            self.fail('replaced missing journal')

    def reviewed_roster(self):
        stop = self.stopped()
        with self.lock(after_paging=stop, review=self.run) as ledger:
            for i, track in enumerate(('effort', 'mixed-prefix', 'cpu-overlap', 'duo'), 20):
                ledger.reserve(i, track, 'd'*64)
                self.clock.return_value += 20
                ledger.finish(True, 'completed')
        return stop, hashlib.sha256((self.folder/'remainder.jsonl').read_bytes()).hexdigest()

    def test_single_diagnostic_is_chained_to_the_sealed_original_budget(self):
        stop, parent = self.reviewed_roster()
        with self.lock(after_paging=stop) as ledger:
            with self.assertRaisesRegex(RuntimeError, 'unauthorized'):
                ledger.reserve(29, g.STUDY, 'e'*64)
            with self.assertRaisesRegex(RuntimeError, 'unmatched'):
                g.stability_ledger(ledger, 'f'*64)
            tip = ledger.prev
            g.stability_ledger(ledger, parent)
            self.assertFalse(ledger.path.exists())
            with self.assertRaisesRegex(RuntimeError, 'unauthorized'):
                ledger.reserve(29, 'quad', 'e'*64)
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                ledger.reserve(22, g.STUDY, 'e'*64)
            first = ledger.reserve(29, g.STUDY, 'e'*64)
            self.assertEqual((first['prev'], first['seconds']), (tip, 900))
            self.clock.return_value += 300
            ledger.finish(True, 'completed')
        with self.lock(after_paging=stop) as ledger:
            self.assertEqual(ledger.prev, tip)
            self.assertAlmostEqual(ledger.used, 150.34)
            with self.assertRaisesRegex(RuntimeError, 'unauthorized'):
                ledger.reserve(30, 'quad', 'f'*64)
            g.stability_ledger(ledger, parent)
            self.assertAlmostEqual(ledger.used, 450.34)
            self.assertEqual(ledger.start, 100)
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                ledger.reserve(30, g.STUDY, 'e'*64)
        self.assertEqual(hashlib.sha256((self.folder/'remainder.jsonl').read_bytes()).hexdigest(), parent)
        ledger.path.unlink()
        with self.lock(after_paging=stop) as ledger, self.assertRaises(FileNotFoundError):
            g.stability_ledger(ledger, parent)

    def test_incomplete_or_expired_stability_window_cannot_restart(self):
        stop, parent = self.reviewed_roster()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, parent)
            ledger.reserve(29, g.STUDY, 'e'*64)
        with self.lock(after_paging=stop) as ledger, self.assertRaisesRegex(RuntimeError, 'unresolved'):
            g.stability_ledger(ledger, parent)
        self.clock.return_value = 100+g.LIFETIME
        with self.assertRaisesRegex(RuntimeError, 'expiry'), self.lock(after_paging=stop):
            self.fail('extended original clock')

    def test_stability_cannot_reopen_shortened_campaign_or_exceed_allowance(self):
        stop = self.stopped()
        with self.lock(after_paging=stop, review=self.run) as ledger:
            with self.assertRaisesRegex(RuntimeError, 'unmatched'):
                g.stability_ledger(ledger, hashlib.sha256(ledger.path.read_bytes()).hexdigest())
            for i, track in enumerate(('effort', 'mixed-prefix', 'cpu-overlap', 'duo'), 20):
                ledger.reserve(i, track, 'a'*64)
                ledger.finish(True, 'completed')
            g.stability_ledger(ledger, hashlib.sha256(ledger.path.read_bytes()).hexdigest())
            ledger.used = g.TOTAL-899
            with self.assertRaisesRegex(RuntimeError, 'exhausted'):
                ledger.reserve(29, g.STUDY, 'e'*64)
            ledger.used = 1000
            self.clock.return_value = 100+g.LIFETIME-899
            with self.assertRaisesRegex(RuntimeError, 'exhausted'):
                ledger.reserve(29, g.STUDY, 'e'*64)
            self.assertFalse(ledger.path.exists())

    def stability_return(self):
        stop, prior = self.reviewed_roster()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            ledger.reserve(29, g.STUDY, 'e'*64)
            self.clock.return_value += 250
            ledger.finish(True, 'rejected')
            return stop, prior, hashlib.sha256(ledger.path.read_bytes()).hexdigest()

    def test_policy_requires_retained_stock_charge_and_single_use_witness(self):
        stop, prior, parent = self.stability_return()
        with self.lock(after_paging=stop) as ledger:
            with self.assertRaises(RuntimeError):
                g.policy_ledger(ledger, 'draft-costs', parent)
            g.stability_ledger(ledger, prior)
            with self.assertRaisesRegex(RuntimeError, 'predecessor'):
                g.policy_ledger(ledger, 'draft-costs', 'f'*64)
            history = g.policy_ledger(ledger, 'draft-costs', parent)
            self.assertEqual(history, (g.STUDY,))
            self.assertAlmostEqual(ledger.used, 400.34)
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                ledger.reserve(29, 'draft-costs', 'a'*64)
            ledger.reserve(31, 'draft-costs', 'a'*64)
            self.clock.return_value += 210
            ledger.finish(True, 'completed')
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, 'draft-costs', parent)
            self.assertAlmostEqual(ledger.used, 610.34)
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                ledger.reserve(32, 'draft-costs', 'a'*64)
            ledger.path.unlink()
        with self.assertRaises(FileNotFoundError), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, 'draft-costs', parent)

    def test_placement_carries_rejected_scheduling_charge_without_reopening_it(self):
        stop, prior, stability = self.stability_return()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, 'draft-costs', stability)
            ledger.reserve(31, 'draft-costs', 'a'*64)
            self.clock.return_value += 225
            ledger.finish(True, 'rejected')
            draft = hashlib.sha256(ledger.path.read_bytes()).hexdigest()
            tip = ledger.prev
        with self.assertRaisesRegex(RuntimeError, 'predecessor'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, 'expert-placement', stability)
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            self.assertEqual(g.policy_ledger(ledger, 'expert-placement', draft), (g.STUDY, 'draft-costs'))
            self.assertAlmostEqual(ledger.used, 625.34)
            self.assertEqual(ledger.start, 100)
            reservation = ledger.reserve(32, 'expert-placement', 'b'*64)
            self.assertEqual((reservation['prev'], reservation['seconds']), (tip, 780))
            self.clock.return_value += 170
            ledger.finish(True, 'completed')
        with self.assertRaisesRegex(RuntimeError, 'later policy'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, 'draft-costs', stability)
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, 'expert-placement', draft)
            self.assertAlmostEqual(ledger.used, 795.34)
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                ledger.reserve(33, 'expert-placement', 'c'*64)

    def test_capture_is_single_use_and_needs_the_entire_previous_chain(self):
        stop, prior, parent = self.stability_return()
        for issue, track in ((31, 'draft-costs'), (32, 'expert-placement')):
            with self.assertRaisesRegex(RuntimeError, 'both policy handbacks'), self.lock(after_paging=stop) as ledger:
                g.stability_ledger(ledger, prior)
                g.policy_ledger(ledger, g.CAPTURE, parent)
            with self.lock(after_paging=stop) as ledger:
                g.stability_ledger(ledger, prior)
                g.policy_ledger(ledger, track, parent)
                ledger.reserve(issue, track, 'a'*64)
                self.clock.return_value += 100
                ledger.finish(True, 'rejected')
                parent = hashlib.sha256(ledger.path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(RuntimeError, 'predecessor'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.CAPTURE, 'f'*64)
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            history = g.policy_ledger(ledger, g.CAPTURE, parent)
            self.assertEqual(history, (g.STUDY, 'draft-costs', 'expert-placement'))
            self.assertAlmostEqual(ledger.used, 600.34)
            self.assertEqual(ledger.reserve(37, g.CAPTURE, 'b'*64)['seconds'], 480)
            self.clock.return_value += 90
            ledger.finish(True, 'completed')
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.CAPTURE, parent)
            self.assertAlmostEqual(ledger.used, 690.34)
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                ledger.reserve(38, g.CAPTURE, 'c'*64)
            ledger.path.unlink()
        with self.assertRaises(FileNotFoundError), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.CAPTURE, parent)

    def capture_return(self, outcome):
        stop, prior, parent = self.stability_return()
        for issue, track in ((31, 'draft-costs'), (32, 'expert-placement'), (37, g.CAPTURE)):
            with self.assertRaisesRegex(RuntimeError, 'full capture chain'), self.lock(after_paging=stop) as ledger:
                g.stability_ledger(ledger, prior)
                g.policy_ledger(ledger, g.MINIMUM, parent)
            with self.lock(after_paging=stop) as ledger:
                g.stability_ledger(ledger, prior)
                g.policy_ledger(ledger, track, parent)
                ledger.reserve(issue, track, 'a'*64)
                self.clock.return_value += 100
                ledger.finish(True, outcome if track == g.CAPTURE else 'rejected')
                parent = hashlib.sha256(ledger.path.read_bytes()).hexdigest()
        return stop, prior, parent

    def test_rejected_capture_does_not_admit_minimum_one(self):
        stop, prior, parent = self.capture_return('rejected')
        with self.assertRaisesRegex(RuntimeError, 'completed capture'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.MINIMUM, parent)

    def test_minimum_one_binds_the_capture_and_never_renews_a_spent_window(self):
        stop, prior, parent = self.capture_return('completed')
        with self.assertRaisesRegex(RuntimeError, 'predecessor'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.MINIMUM, 'e'*64)
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            history = g.policy_ledger(ledger, g.MINIMUM, parent)
            self.assertEqual(history, (g.STUDY, *g.POLICY_CAPS, g.CAPTURE))
            self.assertAlmostEqual(ledger.used, 700.34)
            self.assertEqual(ledger.reserve(39, g.MINIMUM, 'b'*64)['seconds'], 780)
            self.clock.return_value += 200
            ledger.finish(True, 'rejected')
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.MINIMUM, parent)
            self.assertAlmostEqual(ledger.used, 900.34)
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                ledger.reserve(40, g.MINIMUM, 'c'*64)
            ledger.path.unlink()
        with self.assertRaises(FileNotFoundError), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.MINIMUM, parent)

    def test_forced_frontier_requires_released_rejection_and_preserves_charge(self):
        stop, prior, parent = self.capture_return('completed')
        with self.assertRaisesRegex(RuntimeError, 'minimum-one handback'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.FRONTIER, parent)
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.MINIMUM, parent)
            ledger.reserve(39, g.MINIMUM, 'a'*64)
            self.clock.return_value += 113
            ledger.finish(True, 'rejected')
            sealed = hashlib.sha256(ledger.path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(RuntimeError, 'predecessor'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.FRONTIER, parent)
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            history = g.policy_ledger(ledger, g.FRONTIER, sealed)
            self.assertEqual(history[-1], g.MINIMUM)
            self.assertAlmostEqual(ledger.used, 813.34)
            self.assertEqual(ledger.reserve(41, g.FRONTIER, 'b'*64)['seconds'], 480)
            self.clock.return_value += 140
            ledger.finish(True, 'completed')
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.FRONTIER, sealed)
            self.assertAlmostEqual(ledger.used, 953.34)
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                ledger.reserve(42, g.FRONTIER, 'c'*64)

    def test_no_listener_arithmetic_inherits_the_forced_charge_once(self):
        stop, prior, parent = self.capture_return('completed')
        for no, name, outcome in ((39, g.MINIMUM, 'rejected'), (41, g.FRONTIER, 'completed')):
            with self.assertRaisesRegex(RuntimeError, 'forced handback'), self.lock(after_paging=stop) as ledger:
                g.stability_ledger(ledger, prior)
                g.policy_ledger(ledger, g.ARITHMETIC, parent)
            with self.lock(after_paging=stop) as ledger:
                g.stability_ledger(ledger, prior)
                g.policy_ledger(ledger, name, parent)
                ledger.reserve(no, name, 'a'*64)
                self.clock.return_value += 91
                ledger.finish(True, outcome)
                parent = hashlib.sha256(ledger.path.read_bytes()).hexdigest()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            self.assertEqual(g.policy_ledger(ledger, g.ARITHMETIC, parent)[-1], g.FRONTIER)
            self.assertAlmostEqual(ledger.used, 882.34)
            self.assertEqual(ledger.reserve(42, g.ARITHMETIC, 'b'*64)['seconds'], 420)
            self.clock.return_value += 51
            ledger.finish(True, 'completed')
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.ARITHMETIC, parent)
            self.assertAlmostEqual(ledger.used, 933.34)
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                ledger.reserve(43, g.ARITHMETIC, 'b'*64)

    def arithmetic_return(self, outcome='completed'):
        stop, prior, parent = self.capture_return('completed')
        for no, name, result in ((39, g.MINIMUM, 'rejected'), (41, g.FRONTIER, 'completed'),
                                 (42, g.ARITHMETIC, outcome)):
            with self.assertRaisesRegex(RuntimeError, 'arithmetic handback'), self.lock(after_paging=stop) as ledger:
                g.stability_ledger(ledger, prior)
                g.policy_ledger(ledger, g.TRACE, parent)
            with self.lock(after_paging=stop) as ledger:
                g.stability_ledger(ledger, prior)
                g.policy_ledger(ledger, name, parent)
                ledger.reserve(no, name, 'a'*64)
                self.clock.return_value += 91
                ledger.finish(True, result)
                parent = hashlib.sha256(ledger.path.read_bytes()).hexdigest()
        return stop, prior, parent

    def test_rejected_arithmetic_cannot_start_trace(self):
        stop, prior, parent = self.arithmetic_return('rejected')
        with self.assertRaisesRegex(RuntimeError, 'completed arithmetic'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.TRACE, parent)

    def test_trace_binds_full_cost_even_before_issuing_the_witness(self):
        stop, prior, parent = self.arithmetic_return()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            history = g.policy_ledger(ledger, g.TRACE, parent)
            self.assertEqual(history, (g.STUDY, *g.POLICY_CAPS, g.CAPTURE, g.MINIMUM, g.FRONTIER, g.ARITHMETIC))
            self.assertAlmostEqual(ledger.used, 973.34)
            self.clock.return_value = ledger.start + g.LIFETIME - 479
            with self.assertRaisesRegex(RuntimeError, 'exhausted'):
                ledger.reserve(49, g.TRACE, 'a'*64)
            self.assertFalse(ledger.path.with_suffix('.json').exists())

    def test_fused_probe_accepts_a_released_trace_once_but_not_its_old_parent(self):
        stop, prior, parent = self.arithmetic_return()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.TRACE, parent)
            ledger.reserve(49, g.TRACE, '5'*64)
            self.clock.return_value += 88
            ledger.finish(True, 'completed')
            sha = hashlib.sha256(ledger.path.read_bytes()).hexdigest()
        with self.assertRaises(RuntimeError), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.FUSED, parent)
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            history = g.policy_ledger(ledger, g.FUSED, sha)
            self.assertEqual(history[-2:], (g.ARITHMETIC, g.TRACE))
            self.assertAlmostEqual(ledger.used, 1061.34)
            ledger.reserve(52, g.FUSED, '6'*64)
        with self.assertRaisesRegex(RuntimeError, 'unresolved'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.FUSED, sha)

    def test_pre_admission_skip_cannot_be_filled_after_a_later_reservation(self):
        stop, prior, parent = self.arithmetic_return()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            history = g.policy_ledger(ledger, g.FUSED, parent)
            self.assertEqual(history[-1], g.ARITHMETIC)
            ledger.reserve(52, g.FUSED, '6'*64)
            self.clock.return_value += 36
            ledger.finish(True, 'rejected')
        with self.assertRaisesRegex(RuntimeError, 'later policy'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.TRACE, parent)

    def test_dense_inherits_rejected_fused_charge_and_cannot_reuse_a_skipped_track(self):
        stop, prior, parent = self.arithmetic_return()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.FUSED, parent)
            ledger.reserve(52, g.FUSED, 'd'*64)
            self.clock.return_value += 52
            ledger.finish(True, 'rejected')
            sealed = hashlib.sha256(ledger.path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(RuntimeError, 'predecessor'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.DENSE, parent)
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            history = g.policy_ledger(ledger, g.DENSE, sealed)
            self.assertEqual(history[-2:], (g.ARITHMETIC, g.FUSED))
            self.assertAlmostEqual(ledger.used, 1025.34)
            ledger.reserve(53, g.DENSE, 'e'*64)
            self.clock.return_value += 51
            ledger.finish(True, 'completed')
        with self.assertRaisesRegex(RuntimeError, 'later policy'), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.TRACE, parent)

    def test_missing_trace_journal_never_returns_spent_time(self):
        stop, prior, parent = self.arithmetic_return()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.TRACE, parent)
            ledger.reserve(49, g.TRACE, 'a'*64)
            self.clock.return_value += 91
            ledger.finish(True, 'completed')
            ledger.path.unlink()
        with self.assertRaises(FileNotFoundError), self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            g.policy_ledger(ledger, g.TRACE, parent)

    def test_policy_never_outlives_the_original_lease_or_replaces_a_missing_study(self):
        stop, prior = self.reviewed_roster()
        with self.lock(after_paging=stop) as ledger:
            g.stability_ledger(ledger, prior)
            with self.assertRaisesRegex(RuntimeError, 'missing stability'):
                g.policy_ledger(ledger, 'draft-costs', prior)
            ledger.reserve(29, g.STUDY, 'b'*64)
            ledger.finish(True, 'completed')
            g.policy_ledger(ledger, 'draft-costs', hashlib.sha256(ledger.path.read_bytes()).hexdigest())
            self.clock.return_value = ledger.start + g.LIFETIME - 899
            with self.assertRaisesRegex(RuntimeError, 'exhausted'):
                ledger.reserve(31, 'draft-costs', 'e'*64)
            self.assertFalse(ledger.path.exists())

    def test_second_stop_cannot_be_reviewed_away(self):
        sha = self.stopped()
        with self.lock(after_paging=sha, review=self.run) as ledger:
            ledger.reserve(20, 'duo', 'c'*64)
            with self.assertRaisesRegex(RuntimeError, 'campaign stopped'):
                ledger.finish(False, 'unsafe')
        with self.assertRaisesRegex(RuntimeError, 'campaign stopped'), self.lock(after_paging=sha):
            self.fail('continued after second stop')
        with self.assertRaisesRegex(RuntimeError, 'already opened'), self.lock(after_paging=sha, review=self.run):
            self.fail('overwrote a stopped remainder')

    def test_missing_and_corrupt_state(self):
        with self.assertRaises(FileNotFoundError), self.lock():
            self.fail('missing budget')
        with self.lock(init=True):
            pass
        path = self.folder/'ledger.jsonl'
        path.write_text(path.read_text().replace('5400', '5401'))
        with self.assertRaises(RuntimeError), self.lock():
            self.fail('altered budget')

    def test_no_default_claim_no_foreign_clear(self):
        path = self.root/'lane'
        def update(mutate):
            doc = json.loads(path.read_text())
            mutate(doc)
            path.write_text(json.dumps(doc))
        coord = SimpleNamespace(COORD_PATH=path, update=update, utcnow=lambda: 'now')
        lane = g.Lane(coord, self.run, 'stock')
        with self.assertRaises(FileNotFoundError):
            lane.transition('claim')
        path.touch(mode=0o600)
        for bad in ('{', '{}', '{"schema_version":1,"gpu_lane":{}}'):
            path.write_text(bad)
            with self.assertRaises((ValueError, KeyError, RuntimeError)):
                lane.transition('claim')
        idle = dict(owner='old', state='idle', current_run_id=None, updated_at='before', active_arm='stock')
        def store(**values):
            path.write_text(json.dumps(dict(schema_version=1, gpu_lane=dict(idle, **values))))
        store(current_run_id='unresolved')
        with self.assertRaises(RuntimeError):
            lane.transition('claim')
        store()
        lane.transition('claim')
        lane.transition('arm', 'candidate')
        lane.transition('idle')
        lane.check(idle=True)
        self.assertEqual(json.loads(path.read_text())['gpu_lane']['active_arm'], 'stock')
        store(owner='other', state='running', current_run_id=self.run.name)
        for event in ('blocked', 'idle', 'claim', 'arm'):
            with self.assertRaises(RuntimeError):
                lane.transition(event)
        self.assertEqual(json.loads(path.read_text())['gpu_lane']['owner'], 'other')


class Topology(unittest.TestCase):
    def test_strict_ids_busy_and_width(self):
        slots = [dict(id=i, is_processing=True, n_ctx=131072) for i in range(4)]
        self.assertEqual(Profile.QUAD.slots(slots), list(range(4)))
        for rows in (slots[:2], slots+slots, [slots[0]]*4, [dict(slots[0], id=False), *slots[1:]],
                     [dict(slots[0], is_processing=1), *slots[1:]], [dict(slots[0], n_ctx=32768), *slots[1:]]):
            with self.assertRaises(RuntimeError):
                Profile.QUAD.slots(rows)
        ports = frozenset(range(10001, 10005))
        text = '\n'.join('ESTAB 0 0 127.0.0.1:8080 127.0.0.1:'+str(p) for p in ports)
        clients.check(text, ports, profile=Profile.QUAD)
        for profile in (None, Profile.SOLO, Profile.DUO):
            with self.assertRaises(RuntimeError):
                clients.check(text, ports, profile=profile)
        with self.assertRaises(RuntimeError):
            clients.check(text+'\n'+text, ports, profile=Profile.QUAD)
        with self.assertRaises(RuntimeError):
            clients.check(text.replace('10001', '10009'), ports, profile=Profile.QUAD)
