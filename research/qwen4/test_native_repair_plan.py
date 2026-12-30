"""Portable adversarial tests of the one-shot repair ticket."""
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import native_repair_plan as ticket
import native_session_plan as session
import native_session_result


class RepairTicket(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root/'public-213-AAAAAAAA'
        self.parent = self.root/'public-205-AAAAAAAA'
        self.run.mkdir(mode=0o700)
        self.parent.mkdir(mode=0o700)
        cfg = {'args': ['--pack', '/pack', '--native', '/native', '--ple-gguf', '/ple']}
        requests = {variant: [dict(branch=variant)] * 13 for variant in ('A', 'B')}
        specs = {arm: {'requests': [dict(prompt_ids=[1], max_tokens=1)] * 13} for arm in session.native_inputs.ORDER}
        self.plan = dict(schema=1, at=100, boot='boot', issue=213, track=ticket.TRACK, seconds=1320,
                         recovery=180, minimum_s=1020, arm_s=245, run=str(self.run), cfg=cfg,
                         revision='revision', parent=ticket.PARENT, argv=session.smoke.worker_args(self.run, cfg),
                         inputs={}, diagnostic=dict(marker='fixture', requests=requests, specs=specs),
                         binary_sha256=ticket.BINARY_SHA, program='b'*64)

    def _bind(self, **changes):
        plan = dict(self.plan, **changes)
        plan['bindings'] = session._arm_bindings(plan)
        return plan

    def _write_requests(self):
        for variant, rows in self.plan['diagnostic']['requests'].items():
            path = self.run/f'requests-{variant}.json'
            session.smoke._durable(path, rows)
            self.plan['inputs'][str(path)] = {'sha': self._sha(path)}

    @staticmethod
    def _sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_digest_and_arm_rebinding_cannot_authorize_a_different_ticket(self):
        self._write_requests()
        for change in (dict(issue=205, track=guard.NATIVE_SESSION), dict(parent=session.PARENT),
                       dict(binary_sha256='0'*64)):
            plan = self._bind(**change)
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'unapproved repair'):
                ticket.validate(plan, guard.digest(plan), 110)
            with self.assertRaisesRegex(RuntimeError, 'unapproved repair'):
                ticket.command(self.run, plan, 'A1')
        plan = self._bind(run=str(self.parent), argv=session.smoke.worker_args(self.parent, self.plan['cfg']))
        with self.assertRaisesRegex(RuntimeError, 'campaign directory'):
            ticket.command(self.parent, plan, 'A1')
        with self.assertRaisesRegex(RuntimeError, 'unapproved repair binary'):
            ticket.prepare(SimpleNamespace(), self.run, self.parent, 'revision', binary_sha='0'*64)

    def test_command_denies_drift_in_the_unselected_request(self):
        self._write_requests()
        plan = self._bind()
        _, argv, _ = ticket.command(self.run, plan, 'A1')
        self.assertEqual(argv[-5:], ['--requests-file', str(self.run/'requests-A.json'), '--guarded',
                                     '--session-cache-mib', '512'])
        other = self.run/'requests-B.json'
        original = other.read_bytes()
        other.unlink()
        other.write_bytes(original + b' ')
        other.chmod(0o400)
        with self.assertRaisesRegex(RuntimeError, 'request substitution'):
            ticket.command(self.run, plan, 'A1')

    def test_spent_witness_blocks_second_reservation_after_losing_journal(self):
        plan = self._bind()
        digest = guard.digest(plan)
        attempt = dict(at=110, boot='boot', issue=213, track=ticket.TRACK, seconds=1320, plan=digest)
        with patch.object(guard, 'clock', return_value=111):
            ledger = ticket.Ledger(self.run, attempt, plan)
            ledger.reserve(213, ticket.TRACK, digest)
            ledger.finish(True, 'completed')
            witness = ledger.path.with_suffix('.json')
            original = witness.read_bytes()
            ledger.path.unlink()
            with self.assertRaises(FileExistsError):
                ticket.Ledger(self.run, attempt, plan).reserve(213, ticket.TRACK, digest)
            self.assertEqual(witness.read_bytes(), original)
            self.assertFalse(ledger.path.exists())

    def test_partial_or_duplicate_registration_is_not_a_fresh_ticket(self):
        (self.run/'infer-engine').touch()
        with ticket.registration(self.run, self.root, freeze=True):
            session.smoke._durable(self.run/'requests-A.json', self.plan['diagnostic']['requests']['A'])
        for freeze in (True, False):
            with self.assertRaisesRegex(RuntimeError, 'spent'), ticket.registration(self.run, self.root, freeze=freeze):
                self.fail('accepted a partial registration')
        duplicate = self.root/'public-213-BBBBBBBB'
        duplicate.mkdir(mode=0o700)
        with self.assertRaisesRegex(RuntimeError, 'conflicting'), ticket.registration(duplicate, self.root, freeze=True):
            self.fail('accepted a second registration')

    def test_parent_requires_the_pinned_receipts_and_a_clean_completed_replay(self):
        previous = dict(run=str(self.parent), issue=205, track=guard.NATIVE_SESSION, binary_sha256=ticket.BINARY_SHA)
        returned, handback = {'owner': {'boot': 'boot'}}, {'restored': True}
        files = {name: {} for name in ticket.RECEIPTS} | {
            'plan.json': previous, 'handback.json': handback, 'recovery/verified.json': returned,
        }
        for name, value in files.items():
            path = self.parent/name
            path.parent.mkdir(exist_ok=True, mode=0o700)
            session.smoke._durable(path, value)
        receipts = {name: self._sha(self.parent/name) for name in ticket.RECEIPTS}
        h = SimpleNamespace(D=self.root, guard=SimpleNamespace(sha=self._sha))
        host = dict(clean=True, observer_warning=False, swap_in_pages=0, swap_out_pages=0, terminal_swap_in=0)
        verdict = dict(plan_sha256=guard.digest(previous), proof_sha256=guard.digest(handback), outcome='equal',
                       arms=4, difference=None, interruption='completed', restored=True, deployment=False,
                       host=host, coding={'verified': True})
        with (patch.object(ticket, 'PARENT', verdict['plan_sha256']),
              patch.object(ticket, 'HANDOFF', verdict['proof_sha256']), patch.object(ticket, 'RECEIPTS', receipts),
              patch.object(native_session_result, 'replay', return_value=verdict) as replay):
            self.assertEqual(ticket._predecessor(h, self.parent), (previous, returned))
            replay.assert_called_once_with(self.parent, receipts['diagnostic.json'])
            for change in (dict(host=dict(host, terminal_swap_in=1)), dict(host=dict(host, clean=False)),
                           dict(arms=3), dict(interruption='rejected'), dict(coding=None)):
                replay.return_value = dict(verdict, **change)
                with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'clean handback'):
                    ticket._predecessor(h, self.parent)
            replay.reset_mock()
            substitute = self.root/'public-205-BBBBBBBB'
            substitute.mkdir(mode=0o700)
            session.smoke._durable(substitute/'plan.json', previous)
            with self.assertRaisesRegex(RuntimeError, 'wrong native parent'):
                ticket._predecessor(h, substitute)
            replay.assert_not_called()
            path = self.parent/'comparison/native-paging.json'
            path.unlink()
            session.smoke._durable(path, {'changed': True})
            with self.assertRaisesRegex(RuntimeError, 'changed native predecessor receipt'):
                ticket._predecessor(h, self.parent)
            replay.assert_not_called()


if __name__ == '__main__':
    unittest.main()
