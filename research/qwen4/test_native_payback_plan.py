"""Portable adversarial tests of the one-shot payback ticket."""
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import native_payback_plan as ticket
import native_repair_plan as repair
import native_repair_result
import native_session_plan as session


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PaybackTicket(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root/'public-215-AAAAAAAA'
        self.parent = self.root/'public-213-AAAAAAAA'
        self.run.mkdir(mode=0o700)
        self.parent.mkdir(mode=0o700)

    def _plan(self, *, rows=13):
        cfg = {'args': ['--pack', '/pack', '--native', '/native', '--ple-gguf', '/ple']}
        requests = {variant: [dict(branch=variant)] * rows for variant in ('A', 'B')}
        specs = {arm: {'requests': [dict(prompt_ids=[1], max_tokens=1)] * rows} for arm in session.native_inputs.ORDER}
        plan = dict(schema=1, at=100, boot='boot', issue=215, track=ticket.TRACK, seconds=1320,
                    recovery=180, minimum_s=1020, arm_s=245, run=str(self.run), cfg=cfg,
                    revision='revision', parent=ticket.PARENT, argv=session.smoke.worker_args(self.run, cfg),
                    inputs={str(self.run/'infer-engine'): {'sha': ticket.BINARY_SHA}},
                    diagnostic=dict(marker='fixture', requests=requests, specs=specs),
                    binary_sha256=ticket.BINARY_SHA, program='b'*64)
        plan['bindings'] = session._arm_bindings(plan)
        return plan

    def test_substitute_parent_or_binary_cannot_be_authorized_by_rebinding(self):
        plan = self._plan()
        ticket.validate(plan, guard.digest(plan), 110)
        binary = str(self.run/'infer-engine')
        substitutions = (dict(issue=213, track=repair.TRACK), dict(parent=repair.PARENT),
                         dict(binary_sha256='0'*64), dict(inputs={binary: {'sha': '0'*64}}),
                         dict(inputs={}))
        for change in substitutions:
            changed = dict(plan, **change)
            changed['bindings'] = session._arm_bindings(changed)
            with self.subTest(change=change):
                with self.assertRaisesRegex(RuntimeError, 'payback'):
                    ticket.validate(changed, guard.digest(changed), 110)
                with self.assertRaisesRegex(RuntimeError, 'payback'):
                    ticket.command(self.run, changed, 'B2')
        with self.assertRaisesRegex(RuntimeError, 'unapproved payback binary'):
            ticket.prepare(SimpleNamespace(D=self.root), self.run, self.parent, 'revision', binary_sha='0'*64)

    def test_command_binds_both_request_files_and_validation_requires_thirteen_rows(self):
        plan = self._plan()
        for variant, requests in plan['diagnostic']['requests'].items():
            path = self.run/f'requests-{variant}.json'
            session.smoke._durable(path, requests)
            plan['inputs'][str(path)] = {'sha': _sha(path)}
        plan['bindings'] = session._arm_bindings(plan)
        _, argv, _ = ticket.command(self.run, plan, 'B2')
        self.assertEqual(argv[-5:], ['--requests-file', str(self.run/'requests-B.json'), '--guarded',
                                     '--session-cache-mib', '512'])
        inactive = self.run/'requests-A.json'
        inactive.unlink()
        session.smoke._durable(inactive, plan['diagnostic']['requests']['B'])
        with self.assertRaisesRegex(RuntimeError, 'request substitution'):
            ticket.command(self.run, plan, 'B2')
        short = self._plan(rows=12)
        with self.assertRaisesRegex(RuntimeError, 'request or specification count'):
            ticket.validate(short, guard.digest(short), 110)

    def test_partial_registration_and_spent_witness_are_not_retryable(self):
        (self.run/'infer-engine').touch()
        with ticket.registration(self.run, self.root, freeze=True):
            (self.run/'requests-A.json').touch()
        for freeze in (True, False):
            with self.subTest(freeze=freeze), self.assertRaisesRegex(RuntimeError, 'spent'):
                with ticket.registration(self.run, self.root, freeze=freeze):
                    self.fail('accepted a partial registration')
        for name in ('requests-B.json', 'plan.json'):
            (self.run/name).touch()
        plan = self._plan()
        digest = guard.digest(plan)
        attempt = dict(at=110, boot='boot', issue=215, track=ticket.TRACK, seconds=1320, plan=digest)
        with patch.object(guard, 'clock', return_value=111), ticket.registration(self.run, self.root, freeze=False):
            ledger = ticket.Ledger(self.run, attempt, plan)
            witness = ledger.path.with_suffix('.json')
            ledger.reserve(215, ticket.TRACK, digest)
            prior = witness.read_bytes()
            ledger.path.unlink()
            with self.assertRaises(FileExistsError):
                ticket.Ledger(self.run, attempt, plan).reserve(215, ticket.TRACK, digest)
            self.assertEqual(witness.read_bytes(), prior)
            self.assertFalse(ledger.path.exists())
        with self.assertRaisesRegex(RuntimeError, 'spent'), ticket.registration(self.run, self.root, freeze=False):
            self.fail('accepted a spent registration')
        other = self.root/'public-215-BBBBBBBB'
        other.mkdir(mode=0o700)
        (other/'infer-engine').touch()
        with self.assertRaisesRegex(RuntimeError, 'conflicting'), ticket.registration(other, self.root, freeze=True):
            self.fail('accepted a duplicate ticket')

    def _parent_evidence(self):
        previous = dict(run=str(self.parent), issue=213, track=repair.TRACK, binary_sha256=ticket.BINARY_SHA)
        returned, handback = {'owner': {'boot': 'boot'}}, {'restored': True}
        files = {name: {} for name in ticket.RECEIPTS} | {
            'plan.json': previous, 'handback.json': handback, 'recovery/verified.json': returned,
        }
        for name, value in files.items():
            path = self.parent/name
            path.parent.mkdir(exist_ok=True, mode=0o700)
            session.smoke._durable(path, value)
        receipts = {name: _sha(self.parent/name) for name in ticket.RECEIPTS}
        h = SimpleNamespace(D=self.root, guard=SimpleNamespace(sha=_sha))
        host = dict(clean=True, observer_warning=False, swap_in_pages=0, swap_out_pages=0, terminal_swap_in=0)
        verdict = dict(plan_sha256=guard.digest(previous), proof_sha256=guard.digest(handback), outcome='lead',
                       arms=4, difference=None, interruption='completed', restored=True, deployment=False,
                       host=host, coding=[{'verified': i < 11} for i in range(12)], metrics_sha256=ticket._METRICS_SHA)
        self.enterContext(patch.multiple(ticket, PARENT=verdict['plan_sha256'], HANDOFF=verdict['proof_sha256'],
                                         RECEIPTS=receipts))
        replay = self.enterContext(patch.object(native_repair_result, 'replay', return_value=verdict))
        return h, previous, returned, verdict, replay

    def test_predecessor_requires_the_pinned_lead_and_clean_handback(self):
        h, previous, returned, verdict, replay = self._parent_evidence()
        self.assertEqual(ticket._predecessor(h, self.parent), (previous, returned))
        replay.assert_called_once_with(self.parent, ticket.RECEIPTS['diagnostic.json'])
        wrong_results = (dict(metrics_sha256='0'*64), dict(outcome='retain'), dict(arms=3),
                         dict(difference={'field': 'output'}), dict(interruption='rejected'), dict(restored=False),
                         dict(deployment=True), dict(host=dict(verdict['host'], terminal_swap_in=1)),
                         dict(host=dict(verdict['host'], observer_warning=True)),
                         dict(coding=verdict['coding'][:-1]), dict(coding=[{'verified': False}] * 12))
        for change in wrong_results:
            replay.return_value = dict(verdict, **change)
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'clean handback'):
                ticket._predecessor(h, self.parent)
        replay.reset_mock()
        substitute = self.root/'public-213-BBBBBBBB'
        substitute.mkdir(mode=0o700)
        session.smoke._durable(substitute/'plan.json', previous)
        with self.assertRaisesRegex(RuntimeError, 'wrong native parent'):
            ticket._predecessor(h, substitute)
        replay.assert_not_called()

    def test_changed_grading_or_native_receipts_refuse_predecessor_before_replay(self):
        h, _, _, _, replay = self._parent_evidence()
        for name in ('grading-start.json', 'grading.json', 'native-repairs.jsonl', 'comparison/panel.json',
                     'comparison/native-paging.json', 'recovery/host-final.json'):
            path = self.parent/name
            with self.subTest(receipt=name):
                path.unlink()
                session.smoke._durable(path, {'changed': True})
                with self.assertRaisesRegex(RuntimeError, 'native predecessor receipt'):
                    ticket._predecessor(h, self.parent)
                replay.assert_not_called()
                path.unlink()
                session.smoke._durable(path, {})


if __name__ == '__main__':
    unittest.main()
