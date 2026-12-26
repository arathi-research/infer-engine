import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import deep256_campaign_guard as guard
import deep256_campaign_remainder as remainder
from deep256_panel import Invalid


class ServingEvidence(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.directory = root/'public-campaign-abcdef12'
        self.run = root/'public-5-abcd1234'
        self.work = self.run/'comparison'
        self.work.mkdir(mode=0o700, parents=True)
        self.plan = dict(campaign=str(self.directory), run=str(self.run), issue=5, track='effort',
                         commit='a'*40, spec={'order': ['writer1', 'writer2']}, after_paging='c'*64)
        self.save(self.run/'plan.json', self.plan)
        self.paging = dict(violations=[], warning=False, swap_out_pages=0)
        self.save(self.work/'paging.json', self.paging)
        self.start = dict(issue=5, track='effort', plan=guard.digest(self.plan))
        self.finish = dict(restored=True, outcome='rejected')
        self.source = dict(issue=5, track='effort', code='a'*40)
        self.source['evidence'] = remainder.rejected_digest(self.start, self.finish, self.paging, [])

    @staticmethod
    def save(path, row):
        path.write_text(json.dumps(row))
        path.chmod(0o400)

    def reduce(self):
        return remainder.serving(self.directory, self.source, self.run, (self.start, self.finish, 95), 'c'*64)

    def test_rejection_cannot_be_substituted_or_promoted(self):
        self.assertEqual(self.reduce()[1], 'rejected bracket')
        with self.subTest('earlier offline evidence'):
            self.source['evidence'] = 'b'*64
            with self.assertRaisesRegex(Invalid, 'rejected bracket'):
                self.reduce()
        self.source['evidence'] = remainder.rejected_digest(self.start, self.finish, self.paging, [])
        self.save(self.run/'decision.json', dict(passed=True))
        with self.assertRaisesRegex(Invalid, 'rejected bracket'):
            self.reduce()

    def test_missing_first_arm_or_undrained_worker_blocks_reduction(self):
        arm = self.work/'writer2'
        arm.mkdir(mode=0o700)
        with self.assertRaisesRegex(Invalid, 'arm directories'):
            self.reduce()
        arm = arm.rename(self.work/'writer1')
        self.save(arm/'private.json', {})
        with self.assertRaisesRegex(Invalid, 'arm release'):
            self.reduce()

    def test_resealed_unrelated_plan_or_unreconciled_charge_is_not_a_score(self):
        self.source['code'] = 'b'*40
        with self.assertRaisesRegex(Invalid, 'stale offline'):
            self.reduce()
        self.source['code'] = self.plan['commit']
        self.finish['outcome'] = 'completed'
        path = self.run/'decision.json'
        self.save(path, dict(plan=self.start['plan'], deployment=False, charged_s=25, remaining_s=5375))
        self.source['evidence'] = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(Invalid, 'decision or charge'):
            self.reduce()

    def test_partial_digest_includes_dropped_terminal_case(self):
        folder = self.work/'writer1'
        folder.mkdir(mode=0o700)
        path = folder/'cases.jsonl'
        path.write_text('{"event":"invalid_output","finish":"length"}\n')
        path.chmod(0o600)
        first = remainder.rejected_digest(self.start, self.finish, self.paging, [folder])
        path.write_text('')
        self.assertNotEqual(first, remainder.rejected_digest(self.start, self.finish, self.paging, [folder]))


if __name__ == '__main__':
    unittest.main()
