"""Portable checks for the public diagnostic plan and its per-domain trigger."""
from dataclasses import replace
import json
from pathlib import Path
import unittest

import deep256_hard_controls as controls
import deep256_panel as p
import deep256_public_probes as probes


class PublicProbes(unittest.TestCase):
    def test_rejects_reuse_from_either_original_suite(self):
        record = controls.suites()['dispatch'][0]
        for label in ('primary', 'holdout'):
            with self.subTest(suite=label), self.assertRaisesRegex(p.Invalid, 'repeats an original case'):
                args = json.loads(getattr(record, label).cases)['inputs'][0]
                probes._fixture(record, (args, None))

    def test_plan_changes_with_input_expectation_or_subject_order(self):
        fixtures = probes.suites()
        name = 'dsp_assign'
        fixture = fixtures[name]
        original = probes.manifest(Path(__file__).resolve().parent)['plan_sha256']
        suite = json.loads(fixture.cases)
        suite['inputs'][0][-1] += 1
        changed_input = dict(fixtures, **{name: replace(fixture, cases=json.dumps(suite).encode())})
        changed_expected = dict(fixtures, **{name: replace(fixture, outputs_sha256='0'*64)})
        for change, changed in (('input', changed_input), ('expected', changed_expected),
                                ('order', dict(reversed(fixtures.items())))):
            with self.subTest(change=change):
                self.assertNotEqual(probes._plan_sha256(changed), original)

    def test_detection_threshold_is_per_domain_and_requires_every_gold(self):
        detected = (True, True, False)  # gold passes; even a surviving broken answer is not a gate
        escaped = (True, True, True)
        borderline = [detected]*3 + [escaped]*3
        passing = probes._summary(dict(dispatch=borderline, settlement=borderline))
        self.assertTrue(passing['screen'])
        self.assertEqual(passing['grades'], 36)
        self.assertEqual(passing['near_miss_detected'], 6)
        self.assertEqual(passing['broken_detected'], 0)

        concentrated = probes._summary(dict(dispatch=[detected]*4 + [escaped]*2,
                                            settlement=[detected]*2 + [escaped]*4))
        self.assertEqual(concentrated['near_miss_detected'], 6)
        self.assertFalse(concentrated['screen'])

        lost_gold = probes._summary(dict(dispatch=[(False, False, False)] + borderline[1:],
                                         settlement=borderline))
        self.assertEqual(lost_gold['near_miss_detected'], 6)
        self.assertFalse(lost_gold['screen'])


if __name__ == '__main__':
    unittest.main()
