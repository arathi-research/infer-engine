import unittest
from copy import deepcopy

import deep256_campaign as campaign
import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_campaign_matched as matched
from deep256_panel import Invalid
from test_deep256_arena_score import _Render, _panel
from test_deep256_matched_loader import stock


class MatchedTrial(unittest.TestCase):
    def setUp(self):
        cfg = stock()
        spec = matched.recipe(cfg, 'a' * 64, None)
        self.plan = dict(issue=168, track=guard.MATCHED, cfg=cfg, trial=spec['trial'], spec=spec,
                         binary=down.PINS['helpfix'], inputs={cfg['exe']: dict(sha=down.PINS['helpfix'])})

    def test_isolated_override_and_explicit_cache_are_both_required(self):
        control, candidate = matched.loader.pair(stock())
        for label in matched.ORDER:
            right, wrong = (candidate, control) if label.startswith('B') else (control, candidate)
            self.assertEqual(matched.arm_digest(self.plan, label, right), down.PINS['helpfix'])
            for other in (wrong, stock(), dict(right, extra_env={'STRATA_NO_ARENA_THP': '0'})):
                with self.assertRaises(Invalid):
                    matched.arm_digest(self.plan, label, other)
        self.assertEqual(self.plan['cfg'], stock())
        changed = deepcopy(self.plan)
        changed['trial']['extra_env']['STRATA_NO_ARENA_THP'] = '0'
        with self.assertRaises(Invalid):
            matched.arm_digest(changed, 'B2', changed['trial'])
        with self.assertRaises(Invalid):
            matched.arm_digest(dict(self.plan, issue=138, track=guard.ARENA), 'B1', candidate)

    def test_equal_totals_do_not_mask_changed_suffix_work(self):
        cases = campaign.manifest(_Render())
        arms = {k: _panel(cases, .8 if k.startswith('B') else 1.) for k in matched.ORDER}
        audits = {k: dict(native=dict(matched=True, expert_slots=9379, suffix_offered=3,
                         writer_suffix_offered=3, suffix_by_request=[0, 3] + [0]*22), startup_s=11.)
                  for k in matched.ORDER}
        self.assertTrue(matched.evaluate(arms, audits, dict(cases=cases), clean=True)['timing'])
        audits['B2']['native']['suffix_by_request'][1:3] = [2, 1]
        result = matched.evaluate(arms, audits, dict(cases=cases), clean=True)
        self.assertFalse(result['suffix_rows_match'])
        self.assertFalse(result['timing'])
        self.assertNotIn('startup_s', result['arms']['B1'])
