"""Synthetic receipt chains and isolated control qualification for the revision panel."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
from deep256_panel import Invalid
import deep256_revision_build as proof


def _owner(unit, invocation, inode):
    return dict(unit=unit, group='/test/'+unit, invocation=f'{invocation:032x}', inode=inode, boot='test-boot')


def _passing(_):
    return {name: dict(primary=dict(ok=a), holdout=dict(ok=b))
            for name, a, b in (('gold', True, True), ('broken', False, False), ('near_miss', True, False))}


class RevisionBuild(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.prior = self.root/'public-95-abcdefgh'
        self.run = self.root/'public-113-abcdefgh'
        for path in (self.prior, self.prior/'comparison', self.run):
            path.mkdir(mode=0o700)
        self.before = _owner('stock.service', 1, 21)
        self.after = _owner('stock.service', 2, 22)
        self.scope = dict(issue=95, track=guard.STEP)
        self.grant = dict(self.scope, run=str(self.prior), predecessor=self.before, boot=self.before['boot'],
                          seconds=guard.limit(guard.STEP), at=10.0)
        self.ticket = self.root/proof._TICKET
        ticket_sha = self.save(self.ticket, self.grant)
        self.plan = dict(self.scope, run=str(self.prior), campaign=str(self.prior), predecessor=self.before,
                         binary=proof.down.PINS['helpfix'], seconds=self.grant['seconds'])
        self.start = dict(self.scope, event='reserve', at=20.0, boot=self.grant['boot'],
                          seconds=self.grant['seconds'], prev=guard.digest(self.grant), plan=guard.digest(self.plan))
        self.finish = dict(self.scope, event='finish', at=28.0, boot=self.grant['boot'], prev=guard.digest(self.start),
                           elapsed=8.0, outcome='rejected', restored=True)
        self.pins = {}
        for name, value in {
            'plan.json': self.plan,
            'verifier-step.json': self.start,
            'verifier-step.jsonl': [self.start, self.finish],
            'comparison/paging.json': dict(warning=True, violations=[], swap_out_pages=0),
            'comparison/verified.json': dict(owner=self.after, idle=True, restarted=True),
            'comparison/restored.json': self.after,
            'comparison/before.json': self.before,
            'comparison/router-before.json': _owner('router.service', 3, 23),
            'comparison/router-after.json': _owner('router.service', 4, 24),
            'ledger.jsonl': [dict(event='restored', owner=self.after)],
        }.items():
            self.replace(name, value)
        patches = patch.multiple(proof, _TICKET_SHA=ticket_sha, _PRIOR_FILES=self.pins)
        patches.start()
        self.addCleanup(patches.stop)

    def save(self, path, value):
        if path.exists():
            path.chmod(0o600)
        rows = value if path.suffix == '.jsonl' else [value]
        raw = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows).encode()
        path.write_bytes(raw)
        path.chmod(0o600 if path.suffix == '.jsonl' else 0o400)
        return hashlib.sha256(raw).hexdigest()

    def replace(self, name, value):
        self.pins[name] = self.save(self.prior/name, value)

    def test_owner_proof_rejects_stale_bytes_and_writable_receipts(self):
        owner, _, paths = proof.predecessor(self.root, full=True)
        self.assertEqual(owner, self.after)
        self.assertEqual(paths, {self.ticket, *(self.prior/name for name in self.pins)})
        path = self.prior/'comparison/router-after.json'
        path.chmod(0o600)
        with self.assertRaisesRegex(RuntimeError, 'unsafe private path'):
            proof.predecessor(self.root)
        self.save(path, _owner('router.service', 5, 25))
        with self.assertRaisesRegex(Invalid, 'different revision predecessor receipt'):
            proof.predecessor(self.root)

    def test_rejects_incomplete_or_reinterpreted_prior_journal_even_if_pinned(self):
        path = 'verifier-step.jsonl'
        for finish in (dict(self.finish, restored=False), dict(self.finish, outcome='completed'),
                       dict(self.finish, prev='0'*64), dict(self.finish, elapsed=True)):
            with self.subTest(finish=finish):
                self.replace(path, [self.start, finish])
                with self.assertRaisesRegex(Invalid, 'different revision predecessor reservation'):
                    proof.predecessor(self.root)
        self.replace(path, [self.start])
        with self.assertRaises(ValueError):
            proof.predecessor(self.root)

    def test_rejects_inconsistent_verified_owner_even_if_pinned(self):
        self.replace('comparison/verified.json', dict(owner=self.before, idle=True, restarted=True))
        with self.assertRaisesRegex(RuntimeError, 'stock restoration not verified'):
            proof.predecessor(self.root)

    def test_build_qualifies_once_and_manifest_revalidates_without_grading(self):
        with patch.object(proof.power, 'grade_fixture', side_effect=_passing) as grade:
            result = proof.build(self.run)
            self.assertEqual(grade.call_count, 12)
        stage = self.run/proof.TRACK
        path = stage/'build.json'
        with patch.object(proof.power, 'study', side_effect=AssertionError('replayed controls')):
            receipt, sha = proof.manifest(self.run)
            self.assertEqual(sha, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(sha, result['build_sha256'])
            self.assertEqual(receipt['engine_sha256'], proof.down.PINS['helpfix'])
            self.assertEqual(receipt['control'], proof.power.manifest(proof.HERE))
            self.assertEqual(list(stage.iterdir()), [path])
            self.assertFalse((self.root/f'public-113-{proof.TRACK}.ticket').exists())
            control = proof.power.manifest(proof.HERE)
            with patch.object(proof.power, 'manifest', return_value=dict(control, plan_sha256='0'*64)):
                with self.assertRaisesRegex(Invalid, 'qualification changed'):
                    proof.manifest(self.run)
            receipt['qualification']['fulfillment']['gold_pass_both'] = 5
            self.save(path, receipt)
            with self.assertRaisesRegex(Invalid, 'qualification changed'):
                proof.manifest(self.run)

    def test_failed_controls_leave_no_manifest_or_grant(self):
        for name, verdicts in (('gold', (True, False)), ('broken', (True, False)),
                               ('near_miss', (True, True)), ('near_miss', (False, False))):
            row = _passing(None)
            row[name] = dict(primary=dict(ok=verdicts[0]), holdout=dict(ok=verdicts[1]))
            with self.subTest(variant=name, verdicts=verdicts):
                with patch.object(proof.power, 'grade_fixture', side_effect=[row] + [_passing(None)]*11):
                    with self.assertRaisesRegex(Invalid, 'controls did not qualify'):
                        proof.build(self.run)
                self.assertEqual(list(self.run.iterdir()), [])
                self.assertFalse((self.root/f'public-113-{proof.TRACK}.ticket').exists())

    def test_refuses_to_grade_with_an_existing_grant(self):
        (self.root/f'public-113-{proof.TRACK}.ticket').symlink_to(self.root/'missing')
        with patch.object(proof.power, 'study', side_effect=AssertionError('graded after grant')):
            with self.assertRaisesRegex(Invalid, 'grant already exists'):
                proof.build(self.run)
        self.assertEqual(list(self.run.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
