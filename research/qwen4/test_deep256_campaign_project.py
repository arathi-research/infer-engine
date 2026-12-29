import unittest
from pathlib import Path

import deep256_campaign_project as project
import deep256_campaign_guard as guard
from deep256_panel import Invalid
from test_deep256_project_score import fixture


class ProjectWindow(unittest.TestCase):
    def test_timing_depends_on_capacity_bookends_and_host(self):
        arms, bindings, cases = fixture()
        plan = dict(cases=cases, spec=dict(bindings=bindings))
        audits = {k: dict(native=dict(expert_slots=9400)) for k in project.ORDER}
        self.assertTrue(project.evaluate(arms, audits, plan, clean=True)['timing'])
        for fault in ('paging', 'capacity', 'bookend'):
            with self.subTest(fault=fault):
                audits['S2']['native']['expert_slots'] = 9400 - (fault == 'capacity')
                if fault == 'bookend':
                    arms['S2']['rows'][-1]['answer'] = 'f' * 64
                result = project.evaluate(arms, audits, plan, clean=fault != 'paging')
                self.assertFalse(result['timing'])
                self.assertFalse(result['passed'])
                self.assertNotIn('verified_per_hour', result['domains']['library']['arms']['S1']['full'])

    def test_stock_only_and_wrong_predecessor_cannot_be_substituted(self):
        with self.assertRaises(Invalid):
            project.configuration(dict(cfg={}, trial={'extra_env': {'STRATA_NO_ARENA_THP': '1'}}), 'S1')
        with self.assertRaises(Invalid):
            project.configuration(dict(cfg={}, trial={}), 'A1')
        wrong = project.source.ProjectBuild(167, guard.PROJECT, (138, guard.ARENA, 'f' * 64), (), (), None)
        with self.assertRaises(Invalid):
            wrong.predecessor(Path('/unavailable'))

    def test_foreign_history_cannot_be_substituted(self):
        with self.assertRaises(Invalid):
            project.recipe({'extra_env': {}}, 'a' * 64, {'regression': [dict(name='foreign')]})
