"""Portable adversarial tests for the one-shot private session ticket."""
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import native_inputs
import native_session_inputs
import native_session_plan as ticket
import run_native_parity as controller


class SessionTicket(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root/'public-205-AAAAAAAA'
        self.run.mkdir(mode=0o700)
        cfg = {'args': ['--pack', '/pack', '--native', '/native', '--ple-gguf', '/ple']}
        requests = {variant: [{'op': op} for _ in range(13)] for variant, op in (('A', 'split'), ('B', 'reuse'))}
        specs = {arm: {'requests': [{'prompt_ids': [1], 'max_tokens': 1} for _ in range(13)]}
                 for arm in ticket.native_inputs.ORDER}
        self.plan = dict(schema=1, at=100, boot='boot', issue=205, track=ticket.TRACK, seconds=1320,
                         recovery=180, minimum_s=1020, arm_s=245, run=str(self.run), cfg=cfg,
                         revision='revision', parent=ticket.PARENT, argv=ticket.smoke.worker_args(self.run, cfg),
                         inputs={}, diagnostic=dict(requests=requests, specs=specs), binary_sha256='a'*64,
                         program='b'*64)
        self.plan['bindings'] = ticket._arm_bindings(self.plan)
        self.digest = guard.digest(self.plan)
        self.attempt = dict(at=110, boot='boot', issue=205, track=ticket.TRACK, seconds=1320, plan=self.digest)

    def _write_pair(self):
        for variant, rows in self.plan['diagnostic']['requests'].items():
            path = self.run/f'requests-{variant}.json'
            ticket.smoke._durable(path, rows)
            self.plan['inputs'][str(path)] = {'sha': hashlib.sha256(path.read_bytes()).hexdigest()}
        self.plan['bindings'] = ticket._arm_bindings(self.plan)

    def test_shared_arm_order_and_session_constants(self):
        self.assertIs(ticket.native_inputs, native_inputs)
        self.assertEqual(ticket.native_inputs.ORDER, ('A1', 'B1', 'B2', 'A2'))
        self.assertEqual((ticket.NROWS, ticket.CACHE_MIB),
                         (native_session_inputs.NROWS, native_session_inputs.CACHE_MIB))

    def test_partial_freeze_cannot_be_retried_or_admitted(self):
        (self.run/'infer-engine').touch()
        with patch.object(guard, 'private'):
            with ticket.registration(self.run, self.root, freeze=True):
                ticket.smoke._durable(self.run/'requests-A.json', self.plan['diagnostic']['requests']['A'])
            for freeze in (True, False):
                with self.subTest(freeze=freeze), self.assertRaisesRegex(RuntimeError, 'spent'):
                    with ticket.registration(self.run, self.root, freeze=freeze):
                        self.fail('accepted partially frozen ticket')

    def test_arm_bindings_include_branch_identity(self):
        altered = deepcopy(self.plan)
        altered['diagnostic']['requests']['A'][0]['branch'] = 'other'
        with self.assertRaisesRegex(RuntimeError, 'bindings'):
            ticket.validate(altered, guard.digest(altered), 110)

    def test_validate_rejects_repriced_rebound_and_expired_plans(self):
        ticket.validate(self.plan, self.digest, 110)
        ticket.validate(self.plan, self.digest, 100 + guard.LIFETIME - ticket.CAP)
        for change in (dict(issue=203), dict(track=guard.NATIVE_PREFILL), dict(schema=0), dict(parent='c'*64),
                       dict(seconds=1080), dict(recovery=0), dict(minimum_s=1019), dict(arm_s=145),
                       dict(argv=[*self.plan['argv'], '--session-cache-mib', '513'])):
            altered = dict(self.plan, **change)
            altered['bindings'] = ticket._arm_bindings(altered)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                ticket.validate(altered, guard.digest(altered), 110)
        for now in (99, 100 + guard.LIFETIME - ticket.CAP + 1):
            with self.assertRaisesRegex(RuntimeError, 'rollback'):
                ticket.validate(self.plan, self.digest, now)
        with self.assertRaises(RuntimeError):
            ticket.validate(dict(self.plan, revision='other'), self.digest, 110)

    def test_even_rebound_plans_cannot_change_request_or_specification_counts(self):
        for kind, variant in (('requests', 'B'), ('specs', 'A2')):
            for change in (-1, 1):
                altered = deepcopy(self.plan)
                rows = altered['diagnostic'][kind][variant]
                if kind == 'specs':
                    rows = rows['requests']
                if change < 0:
                    rows.pop()
                else:
                    rows.append(rows[0])
                altered['bindings'] = ticket._arm_bindings(altered)
                with self.subTest(kind=kind, change=change), self.assertRaisesRegex(RuntimeError, 'count'):
                    ticket.validate(altered, guard.digest(altered), 110)

    def test_command_changes_only_request_path_and_appends_cache_arguments(self):
        self._write_pair()
        for arm in ('A1', 'B1', 'B2', 'A2'):
            binary, argv, sha = ticket.command(self.run, self.plan, arm)
            self.assertEqual((binary, sha), (self.run/'infer-engine', 'a'*64))
            self.assertEqual(argv[:-5], self.plan['argv'][:-3])
            self.assertEqual(argv[-5:], ['--requests-file', str(self.run/f'requests-{arm[0]}.json'),
                                         '--guarded', '--session-cache-mib', '512'])
        with self.assertRaises(RuntimeError):
            ticket.command(self.run, self.plan, 'A3')
        for suffix in (['--study-file', '/other'], ['--prefill-mode', 'batched'], ['--boundary-file', '/other'],
                       ['--requests-file', '/other', '--guarded']):
            altered = dict(self.plan, argv=[*self.plan['argv'], *suffix])
            altered['bindings'] = ticket._arm_bindings(altered)
            with self.subTest(suffix=suffix), self.assertRaisesRegex(RuntimeError, 'template'):
                ticket.command(self.run, altered, 'A1')

    def test_request_authorization_covers_unselected_file_and_exact_bytes(self):
        self._write_pair()
        path = self.run/'requests-B.json'
        original = path.read_bytes()
        for replacement in ((self.run/'requests-A.json').read_bytes(), original + b' '):
            path.unlink()
            path.write_bytes(replacement)
            path.chmod(0o400)
            with self.assertRaisesRegex(RuntimeError, 'substitution'):
                ticket.command(self.run, self.plan, 'A1')

    def test_exact_reservation_cutoff_and_boot_binding(self):
        with self.assertRaises(RuntimeError):
            ticket.Ledger(self.run, dict(self.attempt, boot='other'), self.plan)
        with patch.object(guard, 'clock', return_value=110):
            ledger = ticket.Ledger(self.run, self.attempt, self.plan)
        deadline = 110 + 1320 - 180 - 1020
        for now in (109, deadline):
            with patch.object(guard, 'clock', return_value=now), self.assertRaisesRegex(RuntimeError, 'late'):
                ledger.reserve(205, ticket.TRACK, self.digest)
        self.assertFalse(ledger.path.exists())
        with patch.object(guard, 'clock', return_value=deadline - 1):
            self.assertEqual(ledger.reserve(205, ticket.TRACK, self.digest)['seconds'], 1320)

    def test_cancelled_fresh_admission_cannot_be_retried(self):
        (self.run/'infer-engine').touch()
        with patch.object(guard, 'private'):
            with ticket.registration(self.run, self.root, freeze=True):
                self._write_pair()
                ticket.smoke._durable(self.run/'plan.json', self.plan)
            with self.assertRaisesRegex(RuntimeError, 'spent'), ticket.registration(self.run, self.root, freeze=True):
                self.fail('accepted frozen ticket as fresh')
            window = SimpleNamespace(Window=None, operator=lambda: None)
            with (patch.dict('sys.modules', {'deep256_campaign_window': window}),
                  patch.object(controller.native_headroom, 'quiet', side_effect=KeyboardInterrupt),
                  patch.object(ticket.smoke, '_unchanged')):
                with self.assertRaises(KeyboardInterrupt), ticket.registration(self.run, self.root, freeze=False):
                    controller._execute_window(None, self.run, self.plan, None, None, protocol=ticket)
            self.assertTrue((self.run/'admission-start.json').exists())
            self.assertFalse((self.run/'attempt.json').exists())
            with self.assertRaisesRegex(RuntimeError, 'spent'), ticket.registration(self.run, self.root, freeze=False):
                self.fail('accepted second admission')
            other = self.root/'public-205-BBBBBBBB'
            other.mkdir()
            with self.assertRaisesRegex(RuntimeError, 'conflicting'), ticket.registration(other, self.root, freeze=True):
                self.fail('accepted second registration')

    def test_wrong_parent_identity_is_rejected_before_replay(self):
        h = SimpleNamespace(D=self.root)
        with (patch.object(guard, 'private'), patch.object(ticket.smoke, '_sealed', return_value={}),
              patch.object(ticket.native_prefill_result, 'replay') as replay):
            with self.assertRaisesRegex(RuntimeError, 'parent'):
                ticket._predecessor(h, self.root/'public-203-AAAAAAAA')
            replay.assert_not_called()

    def test_only_the_replayed_negative_predecessor_with_safe_return_is_allowed(self):
        parent = self.root/'public-203-AAAAAAAA'
        previous = dict(run=str(parent), issue=203, track=guard.NATIVE_PREFILL)
        handback, returned = {'restored': True}, {'owner': {'boot': 'boot'}}
        replayed = dict(plan_sha256=guard.digest(previous), proof_sha256=guard.digest(handback), arms=2,
                        outcome='mismatch', interruption='rejected', restored=True, coding=None, timing=False,
                        deployment=False, host=dict(swap_in_pages=1, swap_out_pages=0, clean=False),
                        difference=dict(left='A1', right='B1', control_request=0, request=0,
                                        position=55, field='relative_l1'))
        mapping = {parent/'plan.json': previous, parent/'handback.json': handback,
                   parent/'recovery/verified.json': returned}
        h = SimpleNamespace(D=self.root, guard=SimpleNamespace(sha=lambda p: ticket.RECEIPTS[str(p.relative_to(parent))]))
        with (patch.object(guard, 'private'), patch.object(guard, 'owned'),
              patch.object(ticket, 'PARENT', guard.digest(previous)), patch.object(ticket, 'HANDOFF', guard.digest(handback)),
              patch.object(ticket.smoke, '_sealed', side_effect=mapping.__getitem__),
              patch.object(ticket.native_prefill_result, 'replay', return_value=replayed) as replay):
            self.assertEqual(ticket._predecessor(h, parent), (previous, returned))
            replay.assert_called_once_with(parent, ticket.RECEIPTS['diagnostic.json'])
            h.guard.sha = lambda p: ('0'*64 if p.name == 'panel.json'
                                     else ticket.RECEIPTS[str(p.relative_to(parent))])
            with self.assertRaisesRegex(RuntimeError, 'receipt'):
                ticket._predecessor(h, parent)
            h.guard.sha = lambda p: ticket.RECEIPTS[str(p.relative_to(parent))]
            for change in (dict(outcome='equal'), dict(arms=4), dict(interruption='completed'), dict(restored=False),
                           dict(plan_sha256='d'*64), dict(proof_sha256='c'*64), dict(timing=True),
                           dict(difference=None)):
                replay.return_value = dict(replayed, **change)
                with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'handback'):
                    ticket._predecessor(h, parent)


if __name__ == '__main__':
    unittest.main()
