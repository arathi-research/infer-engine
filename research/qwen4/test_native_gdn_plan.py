"""Portable adversarial tests of the one-shot GDN ticket."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import native_gdn_plan as ticket
import native_payback_plan as payback
import native_payback_result
import native_session_plan as session


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class GdnTicket(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root/'public-217-AAAAAAAA'
        self.parent = self.root/'public-215-AAAAAAAA'
        self.run.mkdir(mode=0o700)
        self.parent.mkdir(mode=0o700)
        self.enterContext(patch.object(ticket, 'BINARY_SHA', 'a'*64))

    def _plan(self, rows=13):
        cfg = {'args': ['--pack', '/pack', '--native', '/native', '--ple-gguf', '/ple']}
        requests = {variant: [dict(op='save')] * rows for variant in ('A', 'B')}
        specs = {arm: {'requests': [dict(prompt_ids=[1], max_tokens=1)] * rows}
                 for arm in session.native_inputs.ORDER}
        plan = dict(schema=1, at=100, boot='boot', issue=217, track=ticket.TRACK, seconds=1320,
                    recovery=180, minimum_s=1020, arm_s=245, run=str(self.run), cfg=cfg,
                    revision='revision', parent=ticket.PARENT, argv=session.smoke.worker_args(self.run, cfg),
                    inputs={str(self.run/'infer-engine'): {'sha': ticket.BINARY_SHA}},
                    diagnostic=dict(marker='fixture', requests=requests, specs=specs),
                    binary_sha256=ticket.BINARY_SHA, program='b'*64)
        plan['bindings'] = session._arm_bindings(plan)
        return plan

    def test_identity_counts_modes_and_both_file_seals(self):
        plan = self._plan()
        for variant, rows in plan['diagnostic']['requests'].items():
            path = self.run/f'requests-{variant}.json'
            session.smoke._durable(path, rows)
            plan['inputs'][str(path)] = {'sha': _sha(path)}
        plan['bindings'] = session._arm_bindings(plan)
        ticket.validate(plan, guard.digest(plan), 110)
        for arm, variant, mode in (('A1', 'A', 'host'), ('B1', 'B', 'device'),
                                   ('B2', 'B', 'device'), ('A2', 'A', 'host')):
            _, argv, sha = ticket.command(self.run, plan, arm)
            self.assertEqual(argv[-7:], ['--requests-file', str(self.run/f'requests-{variant}.json'),
                                         '--guarded', '--session-cache-mib', '512', '--session-gdn', mode])
            self.assertEqual(sha, ticket.BINARY_SHA)
        for change in (dict(parent=payback.PARENT), dict(binary_sha256=payback.BINARY_SHA),
                       dict(inputs={}), dict(issue=215, track=payback.TRACK)):
            altered = dict(plan, **change)
            altered['bindings'] = session._arm_bindings(altered)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                ticket.validate(altered, guard.digest(altered), 110)
        short = self._plan(12)
        with self.assertRaisesRegex(RuntimeError, 'count'):
            ticket.validate(short, guard.digest(short), 110)
        path = self.run/'requests-A.json'
        content = path.read_bytes()
        path.unlink()
        path.write_bytes(content + b' ')
        path.chmod(0o400)
        with self.assertRaisesRegex(RuntimeError, 'request substitution'):
            ticket.command(self.run, plan, 'B2')
        changed = self._plan()
        changed['diagnostic']['requests']['A'] = [dict(op='split')] * 13
        changed['bindings'] = session._arm_bindings(changed)
        with self.assertRaisesRegex(RuntimeError, 'different GDN request sets'):
            ticket.validate(changed, guard.digest(changed), 110)

    def test_spent_registration_cannot_be_reused(self):
        (self.run/'infer-engine').touch()
        with ticket.registration(self.run, self.root, freeze=True):
            (self.run/'requests-A.json').touch()
        for freeze in (True, False):
            with self.assertRaisesRegex(RuntimeError, 'spent'):
                with ticket.registration(self.run, self.root, freeze=freeze):
                    self.fail('accepted spent admission')

    def test_exact_rejected_predecessor_and_receipts(self):
        previous = dict(run=str(self.parent), issue=215, track=payback.TRACK, binary_sha256=payback.BINARY_SHA)
        returned, handback = {'owner': {'boot': 'boot'}}, {'restored': True}
        files = {name: {} for name in ticket.RECEIPTS} | {
            'plan.json': previous, 'handback.json': handback, 'recovery/verified.json': returned}
        for name, value in files.items():
            path = self.parent/name
            path.parent.mkdir(exist_ok=True, mode=0o700)
            session.smoke._durable(path, value)
        receipts = {name: _sha(self.parent/name) for name in ticket.RECEIPTS}
        host = dict(clean=False, observer_warning=True, observer_samples=448, swap_in_pages=1,
                    swap_out_pages=0, terminal_swap_in=0)
        verdict = dict(plan_sha256=guard.digest(previous), proof_sha256=guard.digest(handback),
                       metrics_sha256=ticket._METRICS_SHA, outcome='return_review', arms=4, difference=None,
                       coding=None, timing=False, interruption='rejected', restored=True, deployment=False, host=host)
        h = SimpleNamespace(D=self.root, guard=SimpleNamespace(sha=_sha))
        with patch.multiple(ticket, PARENT=verdict['plan_sha256'], HANDOFF=verdict['proof_sha256'], RECEIPTS=receipts), \
             patch.object(native_payback_result, 'replay', return_value=verdict) as replay:
            self.assertEqual(ticket._predecessor(h, self.parent), (previous, returned))
            for change in (dict(outcome='lead'), dict(interruption='completed'), dict(coding=[]),
                           dict(metrics_sha256='0'*64), dict(restored=False),
                           dict(host=dict(host, swap_in_pages=0)), dict(host=dict(host, terminal_swap_in=1))):
                replay.return_value = dict(verdict, **change)
                with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'unrecognized payback'):
                    ticket._predecessor(h, self.parent)
            replay.return_value = verdict
            path = self.parent/'comparison/paging.json'
            path.unlink()
            session.smoke._durable(path, {'warning': False})
            with self.assertRaisesRegex(RuntimeError, 'predecessor receipt'):
                ticket._predecessor(h, self.parent)
            path.unlink()
            session.smoke._durable(path, {})
            marker = self.parent/'grading-start.json'
            marker.symlink_to(self.parent/'absent')
            with self.assertRaisesRegex(RuntimeError, 'unexpected payback grading'):
                ticket._predecessor(h, self.parent)
            marker.unlink()
            session.smoke._durable(self.parent/'grading.json', {})
            with self.assertRaisesRegex(RuntimeError, 'unexpected payback grading'):
                ticket._predecessor(h, self.parent)


if __name__ == '__main__':
    unittest.main()
