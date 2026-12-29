"""Portable panel checks; never execute a submitted function outside the sandbox."""
import json
from pathlib import Path
import unittest

import deep256_panel as p
import deep256_repair_power as power


def _problem():
    return ('adjust', 'Return the incremented value.', 'def adjust(x): return x + 1',
            'def adjust(x): return x - 1', tuple(([i], i + 1) for i in range(4)),
            tuple(([i], i + 1) for i in range(4, 7)), 'def adjust(x): return x % 4 + 1')


def _row(gold=(True, True), broken=(False, False), near=(True, False)):
    return {label: dict(primary=dict(ok=a), holdout=dict(ok=b))
            for label, (a, b) in (('gold', gold), ('broken', broken), ('near_miss', near))}


class RepairPower(unittest.TestCase):
    def test_public_snapshot_excludes_private_controls(self):
        groups = power.suites()
        records = [f for group in groups.values() for f in group]
        self.assertEqual(len({f.primary.task.name for f in records}), 12)
        public = '\n'.join(f.primary.task.prompt for f in records)
        for f in records:
            self.assertIs(f.primary.task, f.holdout.task)
            self.assertTrue(f.primary.broken in f.primary.task.prompt)
            self.assertFalse(f.primary.gold.strip() in public or f.near_miss.strip() in public)
            for fixture in (f.primary, f.holdout):
                cases = p._json(fixture.cases)
                self.assertEqual(set(cases), {'name', 'params', 'helpers', 'inputs'})
                self.assertEqual(cases['helpers'], '')
                for args in cases['inputs']:
                    self.assertFalse(any(text in public for text in (repr(args), json.dumps(args),
                                     json.dumps(args, separators=(',', ':')))))
        fingerprints = json.dumps(power.manifest(Path(power.__file__).parent))
        self.assertFalse(any(f.primary.task.name in fingerprints for f in records))

    def test_reject_invalid_controls_before_grading(self):
        problem = _problem()
        primary, holdout = problem[4:6]
        for field, value in ((0, 'renamed'), (1, ''), (3, 'def adjust(x=3): return x'),
                             (4, primary[:-1]), (5, holdout[:-1]), (5, holdout + (([0], 99),)),
                             (5, holdout + (holdout[0],)), (5, holdout + (([8, 9], 10),)),
                             (5, holdout + (([9], float('nan')),)), (6, 'def adjust(y): return y')):
            with self.subTest(field=field), self.assertRaises(p.Invalid):
                power._fixture('adjust', problem[:field] + (value,) + problem[field+1:])

    def test_combined_kills_are_union_not_holdout_alone(self):
        result = power._summary([_row(), _row(broken=(False, True))])
        self.assertTrue(result['screen'])
        self.assertEqual(result['kills']['broken'], dict(primary=2, holdout=1, combined=2))
        self.assertEqual(result['primary_false_accept_rate'], .5)
        self.assertEqual(result['combined_false_accept_rate'], 0)
        escaped = power._summary([_row(), _row(near=(True, True))])
        self.assertEqual(escaped['combined_false_accept_rate'], .25)
        self.assertFalse(escaped['screen'])

    def test_zero_joint_survival_is_not_sufficient(self):
        for row in (_row(gold=(False, True)), _row(gold=(True, False)), _row(broken=(True, False)),
                    _row(near=(False, False))):
            self.assertFalse(power._summary([_row(), row])['screen'])


if __name__ == '__main__':
    unittest.main()
