import unittest

import deep256_miss_forecast as forecast
from deep256_panel import Invalid


def _visit(layer, *jobs):
    # Complete the physical group with unrelated resident singletons.
    padding = 8*max(job[1] for job in jobs) - sum(job[1] for job in jobs)
    return layer, jobs + tuple((100+i, 1, True) for i in range(padding))


def _threshold():
    # One useful prediction out of two, covering one of ten CPU jobs.
    return (_visit(0, (240, 1, True), (0, 1, False), (1, 1, False), (2, 1, False), (3, 1, False)),
            _visit(0, (241, 1, True), (0, 1, False), (4, 1, False), (5, 1, False)),
            _visit(0, (242, 1, True), (6, 1, False), (7, 1, False), (8, 1, False)))


class MissForecast(unittest.TestCase):
    def test_interleaving_ties_and_current_multiplicity(self):
        writer = (_visit(2, (9, 2, False), (0, 2, False), (7, 3, True), (6, 3, True)),
                  _visit(1, (9, 1, False), (11, 2, False)),
                  _visit(2, (9, 3, False), (7, 1, False), (11, 1, True)),
                  _visit(1, (11, 1, True), (9, 2, False)))
        result = forecast._stratum([writer], 1)
        self.assertEqual((result['cpu_jobs'], result['cpu_rows']), (7, 13))
        for name, rows in (('previous_miss', 3), ('naive', 1)):
            arm = result[name]
            self.assertEqual((arm['predictions'], arm['true_cpu_jobs'], arm['covered_cpu_rows']), (2, 1, rows))
            self.assertEqual((arm['gpu_targets'], arm['absent_targets']), (1, 0))
            self.assertEqual((arm['no_target_cpu_jobs'], arm['no_target_cpu_rows']), (4, 7))
            self.assertEqual((arm['staging_bytes'], arm['unused_bytes']), (3_407_872, 1_703_936))
            self.assertEqual(arm['cpu_row_coverage'], rows/13)
        baseline = result['no_prefetch']
        self.assertEqual((baseline['no_target_cpu_jobs'], baseline['no_target_cpu_rows']), (7, 13))
        self.assertEqual((baseline['staging_bytes'], baseline['true_cpu_jobs']), (0, 0))
        self.assertIsNone(baseline['precision'])
        self.assertFalse(result['screen'])  # More covered rows cannot break a tie in jobs.

    def test_all_hit_visit_clears_history_even_if_expert_returns(self):
        writer = (_visit(0, (0, 1, False)), _visit(0, (1, 1, True)), _visit(0, (0, 1, False)),
                  _visit(0, (0, 1, True)), _visit(0, (0, 2, False)))
        result = forecast._stratum([writer], 1)
        arm = result['previous_miss']
        self.assertEqual((arm['predictions'], arm['wrong_targets'], arm['true_cpu_jobs']), (2, 2, 0))
        self.assertEqual((arm['absent_targets'], arm['gpu_targets']), (1, 1))
        self.assertEqual((arm['no_target_visits'], arm['no_target_cpu_jobs'], arm['no_target_cpu_rows']), (3, 3, 4))
        self.assertEqual((result['naive']['predictions'], result['naive']['covered_cpu_rows']), (4, 2))

    def test_writer_resets_and_inclusive_thresholds(self):
        result = forecast._analyze(iter([_threshold()]*22))
        self.assertTrue(result['screen'])
        for label, count in (('original', 16), ('transfer', 6)):
            arm = result['strata'][label]['previous_miss']
            self.assertEqual((arm['predictions'], arm['no_target_visits']), (2*count, count))
            self.assertEqual((arm['precision'], arm['cpu_job_coverage']), (0.5, 0.1))

    def test_either_stratum_can_reject_on_either_threshold(self):
        good = _threshold()
        imprecise = (*good, _visit(0, (243, 1, True)))
        low_coverage = (*good[:2], _visit(0, (6, 1, False), (7, 1, False), (8, 1, False), (9, 1, False)))
        for bad in (imprecise, low_coverage):
            for i, label in ((15, 'original'), (16, 'transfer')):
                writers = [good]*22
                writers[i] = bad
                result = forecast._analyze(writers)
                self.assertFalse(result['strata'][label]['screen'])
                self.assertFalse(result['screen'])

    def test_empty_cpu_denominator_and_wrong_roster(self):
        writer = (_visit(0, (1, 1, True)),)
        result = forecast._analyze([writer]*22)
        self.assertFalse(result['screen'])
        self.assertIsNone(result['strata']['transfer']['previous_miss']['cpu_job_coverage'])
        for n in (21, 23):
            with self.assertRaises(Invalid):
                forecast._analyze([writer]*n)
