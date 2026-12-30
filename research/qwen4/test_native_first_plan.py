"""Adversarial portable checks for the fixed-slot first-prediction ticket."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import native_first_inputs as inputs
import native_first_plan as ticket
import native_gdn_plan as gdn
import native_gdn_result
import native_payback_oracle
import native_session_plan as session
from test_native_payback_inputs import Fragments, _plan


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FirstTicket(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root/'public-219-AAAAAAAA'
        self.parent = self.root/'public-217-AAAAAAAA'
        self.run.mkdir(mode=0o700)
        self.parent.mkdir(mode=0o700)
        self.enterContext(patch.object(ticket, 'BINARY_SHA', 'a'*64))

    def _plan(self, rows=13):
        cfg = {'args': ['--pack', '/pack', '--native', '/native', '--ple-gguf', '/ple']}
        requests = {variant: [dict(op='save')] * rows for variant in ('A', 'B')}
        specs = {arm: {'requests': [dict(prompt_ids=[1], max_tokens=1)] * rows}
                 for arm in session.native_inputs.ORDER}
        plan = dict(schema=1, at=100, boot='boot', issue=219, track=ticket.TRACK, seconds=ticket.CAP,
                    recovery=180, minimum_s=session.MINIMUM, arm_s=ticket.ARM_SECONDS,
                    run=str(self.run), cfg=cfg, revision='revision', parent=ticket.PARENT,
                    argv=session.smoke.worker_args(self.run, cfg),
                    inputs={str(self.run/'infer-engine'): {'sha': ticket.BINARY_SHA}},
                    diagnostic=dict(marker='fixture', requests=requests, specs=specs),
                    binary_sha256=ticket.BINARY_SHA, program='b'*64)
        for variant, data in requests.items():
            path = self.run/f'requests-{variant}.json'
            session.smoke._durable(path, data)
            plan['inputs'][str(path)] = {'sha': _sha(path)}
        plan['bindings'] = session._arm_bindings(plan)
        return plan

    def test_exact_arm_commands_and_substitutions(self):
        plan = self._plan()
        ticket.validate(plan, guard.digest(plan), 110)
        for arm, slots in (('A1', '4096'), ('B1', '8192'), ('B2', '8192'), ('A2', '4096')):
            binary, argv, sha = ticket.command(self.run, plan, arm)
            self.assertEqual(binary, self.run/'infer-engine')
            self.assertEqual(argv, [*plan['argv'][:11], slots, '--requests-file',
                                    str(self.run/f'requests-{arm[0]}.json'), '--guarded',
                                    '--session-cache-mib', '512', '--session-gdn', 'host', '--session-first'])
            self.assertEqual(sha, ticket.BINARY_SHA)
        for change in (dict(parent=gdn.PARENT), dict(binary_sha256=gdn.BINARY_SHA),
                       dict(inputs={}), dict(issue=gdn.ISSUE, track=gdn.TRACK)):
            altered = dict(plan, **change)
            altered['bindings'] = session._arm_bindings(altered)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                ticket.validate(altered, guard.digest(altered), 110)
        with self.assertRaises(RuntimeError):
            ticket.command(self.run, plan, 'B3')
        altered = dict(plan, argv=[*plan['argv'][:11], '8192', *plan['argv'][12:]])
        altered['bindings'] = session._arm_bindings(altered)
        with self.assertRaises(RuntimeError):
            ticket.command(self.run, altered, 'A1')
        path = self.run/'requests-A.json'
        content = path.read_bytes()
        path.unlink()
        path.write_bytes(content + b' ')
        path.chmod(0o400)
        with self.assertRaisesRegex(RuntimeError, 'request substitution'):
            ticket.command(self.run, plan, 'B2')

    def test_counts_request_equality_and_spent_registration(self):
        plan = self._plan(12)
        with self.assertRaisesRegex(RuntimeError, 'count'):
            ticket.validate(plan, guard.digest(plan), 110)
        plan['diagnostic']['requests']['A'] = [dict(op='reset')] * 12
        plan['bindings'] = session._arm_bindings(plan)
        with self.assertRaisesRegex(RuntimeError, 'different first request'):
            ticket.validate(plan, guard.digest(plan), 110)
        for variant in ('A', 'B'):
            (self.run/f'requests-{variant}.json').unlink()
        (self.run/'infer-engine').touch()
        with ticket.registration(self.run, self.root, freeze=True):
            (self.run/'requests-A.json').touch()
        for freeze in (True, False):
            with self.assertRaisesRegex(RuntimeError, 'spent'):
                with ticket.registration(self.run, self.root, freeze=freeze):
                    self.fail('accepted spent admission')

    def test_authenticated_predecessor_and_each_receipt(self):
        previous = dict(run=str(self.parent), issue=gdn.ISSUE, track=gdn.TRACK, binary_sha256=gdn.BINARY_SHA)
        returned, handback = {'owner': {'boot': 'boot'}}, {'restored': True}
        files = {name: {} for name in ticket.RECEIPTS} | {
            'plan.json': previous, 'handback.json': handback, 'recovery/verified.json': returned}
        for name, value in files.items():
            path = self.parent/name
            path.parent.mkdir(exist_ok=True, mode=0o700)
            session.smoke._durable(path, value)
        receipts = {name: _sha(self.parent/name) for name in ticket.RECEIPTS}
        host = dict(clean=True, observer_warning=False, observer_samples=402, swap_in_pages=0,
                    swap_out_pages=0, terminal_swap_in=0)
        grades = [dict(primary=True, holdout=True, verified=True)] * 3
        verdict = dict(plan_sha256=guard.digest(previous), proof_sha256=guard.digest(handback),
                       metrics_sha256=ticket._METRICS_SHA, outcome='placement_lead', arms=4,
                       difference=None, coding=grades, interruption='completed', restored=True,
                       deployment=False, host=host)
        h = SimpleNamespace(D=self.root, guard=SimpleNamespace(sha=_sha))
        with patch.multiple(ticket, PARENT=verdict['plan_sha256'], HANDOFF=verdict['proof_sha256'], RECEIPTS=receipts), \
             patch.object(native_gdn_result, 'replay', return_value=verdict) as replay, \
             patch.object(native_payback_oracle, 'validate_grade'):
            self.assertEqual(ticket._predecessor(h, self.parent), (previous, returned))
            for change in (dict(outcome='lead'), dict(interruption='rejected'), dict(difference={}),
                           dict(metrics_sha256='0'*64), dict(restored=False), dict(deployment=True),
                           dict(coding=grades[:2]), dict(host=dict(host, swap_in_pages=1)),
                           dict(host=dict(host, observer_warning=True)), dict(host=dict(host, terminal_swap_in=1))):
                replay.return_value = dict(verdict, **change)
                with self.subTest(change=change), self.assertRaises(RuntimeError):
                    ticket._predecessor(h, self.parent)
            replay.return_value = verdict
            for name in receipts:
                path = self.parent/name
                old = path.read_bytes()
                path.unlink()
                path.write_bytes(old + b' ')
                path.chmod(0o400)
                with self.subTest(receipt=name), self.assertRaisesRegex(RuntimeError, 'predecessor receipt'):
                    ticket._predecessor(h, self.parent)
                path.unlink()
                path.write_bytes(old)
                path.chmod(0o400)

    def test_inputs_rebuild_predecessor_and_reject_drift(self):
        ref = Fragments()
        previous = inputs.gdn.make_plan(_plan(ref), ref)
        restored = inputs.make_plan(previous, ref)
        self.assertEqual(restored['requests']['A'], restored['requests']['B'])
        for batch in restored['requests'].values():
            batch[11]['revision'] = batch[10]['revision']
        with self.assertRaisesRegex(ValueError, 'drift'):
            inputs.make_plan(restored, ref)


if __name__ == '__main__':
    unittest.main()
