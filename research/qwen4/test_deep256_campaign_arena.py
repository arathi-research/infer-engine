import unittest
from copy import deepcopy

import deep256_campaign as campaign
import deep256_campaign_arena as arena
import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_panel import Invalid
from test_deep256_arena_score import _Render, _panel


class ArenaCampaign(unittest.TestCase):
    def setUp(self):
        self.stock = dict(exe='/stock', args=['--ple-io', 'ram', '--resident-experts', '--spec', '4',
                                              '--max-context', '262144', '--pool-workers', '13'], extra_env={})
        self.plan = dict(issue=138, track=guard.ARENA, cfg=self.stock, trial=arena.full_arena(self.stock),
                         binary=down.PINS['helpfix'], inputs={'/stock': dict(sha=down.PINS['helpfix'])})

    def test_exact_backing_for_each_cold_worker(self):
        trial = self.plan['trial']
        self.assertEqual(trial['args'], ['--ple-io', 'ram', '--spec', '4', '--max-context', '262144',
                                         '--pool-workers', '13'])
        for label in arena.ORDER:
            right, wrong = (trial, self.stock) if label.startswith('B') else (self.stock, trial)
            self.assertEqual(arena.arm_digest(self.plan, label, right), down.PINS['helpfix'])
            with self.assertRaises(Invalid):
                arena.arm_digest(self.plan, label, wrong)
        changed = deepcopy(self.plan)
        changed['trial']['args'][-1] = '14'
        with self.assertRaises(Invalid):
            arena.arm_digest(changed, 'B2', changed['trial'])

    def test_operand_already_set_or_doubled(self):
        for args in (self.plan['trial']['args'], self.stock['args']+['--resident-experts'],
                     self.stock['args']+['--mmap-experts'], ['--ple-io', 'file', '--resident-experts']):
            with self.subTest(args=args), self.assertRaises(Invalid):
                arena.full_arena(dict(self.stock, args=args))

    def test_equal_answers_do_not_authorize_wrong_profile_or_warning(self):
        cases = campaign.manifest(_Render())
        arms = {label: _panel(cases, .8 if label.startswith('B') else 1.) for label in arena.ORDER}
        for clean, matched, space, suffix in ((False, True, 9398, 3), (True, False, 9398, 3),
                                              (True, True, 9400, 3), (True, True, 9398, 2)):
            audits = {k: dict(native=dict(matched=True, expert_slots=9398, suffix_offered=4,
                                          writer_suffix_offered=3), startup_s=11.) for k in arena.ORDER}
            audits['B2']['native'].update(matched=matched, expert_slots=space, writer_suffix_offered=suffix)
            result = arena.evaluate(arms, audits, dict(cases=cases), clean=clean)
            self.assertTrue(result['parity'])
            self.assertFalse(result['timing'])
            self.assertFalse(result['passed'])
            self.assertNotIn('startup_s', result['arms']['B2'])
