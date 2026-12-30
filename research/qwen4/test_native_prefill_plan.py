"""Portable adversarial tests for the independent prefill ticket."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import native_prefill_plan as ticket


class PrefillTicket(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root/'public-203-AAAAAAAA'
        self.run.mkdir(mode=0o700)
        self.plan = dict(at=100, boot='boot', issue=203, track=ticket.TRACK, seconds=1080,
                         recovery=180, minimum_s=ticket.MINIMUM, arm_s=200, run=str(self.run),
                         revision='revision', parent=ticket.PARENT, argv=['--requests-file', str(self.run/'requests.json'),
                                                                         '--guarded'],
                         inputs={}, diagnostic={}, binary_sha256='a'*64, program='b'*64)
        self.plan['bindings'] = ticket._arm_bindings(self.plan)
        self.digest = guard.digest(self.plan)
        self.attempt = dict(at=110, boot='boot', issue=203, track=ticket.TRACK, seconds=1080, plan=self.digest)

    def test_bad_plan_wrong_issue_and_stale_clock_are_rejected(self):
        ticket.validate(self.plan, self.digest, 110)
        for change in (dict(issue=201), dict(track=guard.NATIVE_PARITY), dict(seconds=420),
                       dict(recovery=0), dict(arm_s=145), dict(minimum_s=185), dict(bindings={})):
            altered = dict(self.plan, **change)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                ticket.validate(altered, guard.digest(altered), 110)
        for now in (99, 100 + guard.LIFETIME - ticket.CAP + 1):
            with self.assertRaises(RuntimeError):
                ticket.validate(self.plan, self.digest, now)
        with self.assertRaises(RuntimeError):
            ticket.Ledger(self.run, dict(self.attempt, issue=201), self.plan)

    def test_commands_bind_modes_paths_and_inputs(self):
        for arm, mode in (('A1', 'verifier'), ('B1', 'batched'), ('B2', 'batched'), ('A2', 'verifier')):
            binary, argv, sha = ticket.command(self.run, self.plan, arm)
            self.assertEqual((binary, sha), (self.run/'infer-engine', 'a'*64))
            self.assertEqual(argv[-6:], ['--prefill-mode', mode, '--study-file',
                                       str(self.run/'comparison'/arm/'study.jsonl'),
                                       '--study-id', self.plan['bindings'][arm]])
        self.assertEqual(len(set(self.plan['bindings'].values())), 4)
        changed = dict(self.plan, argv=[*self.plan['argv'], '--workers', '1'])
        with self.assertRaises(RuntimeError):
            ticket.command(self.run, changed, 'A1')

    def test_spent_ticket_and_sibling_cannot_be_reused(self):
        (self.run/'infer-engine').touch()
        with patch.object(guard, 'private'):
            with ticket.registration(self.run, self.root, freeze=True):
                (self.run/'requests.json').touch()
                (self.run/'plan.json').touch()
            with ticket.registration(self.run, self.root, freeze=False):
                (self.run/'attempt.json').touch()
            with self.assertRaises(RuntimeError), ticket.registration(self.run, self.root, freeze=False):
                self.fail('accepted spent ticket')
            other = self.root/'public-203-BBBBBBBB'
            other.mkdir()
            with self.assertRaises(RuntimeError), ticket.registration(other, self.root, freeze=True):
                self.fail('accepted second ticket')

    def test_wrong_parent_is_rejected_before_admission(self):
        h = SimpleNamespace(D=self.root, MODEL='stock', guard=SimpleNamespace(sha=lambda p: 'release'),
                            native=SimpleNamespace(qwen4_strata_selected_arm=lambda model: ticket.smoke.STOCK_ARM))
        modules = {'deep256_retry_manifest': SimpleNamespace(RELEASE=Path('release'), RELEASE_SHA='release'),
                   'deep256_campaign_window': SimpleNamespace(operator=lambda: self.fail('admitted')),
                   'run_deep256_campaign': SimpleNamespace(revision=lambda issue, track: 'revision')}
        with (patch.dict(sys.modules, modules), patch.object(ticket.shutil, 'disk_usage',
                                                             return_value=SimpleNamespace(free=20 << 30)),
              patch.object(guard, 'private'), patch.object(ticket.smoke, '_sealed', return_value={}),
              self.assertRaisesRegex(RuntimeError, 'parent')):
            ticket.prepare(h, self.run, self.root/'public-201-AAAAAAAA', 'revision', binary_sha='a'*64)


if __name__ == '__main__':
    unittest.main()
