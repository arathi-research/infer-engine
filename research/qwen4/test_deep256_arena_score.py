"""Portable numeric tests of arena receipt parity and paired qualification."""
from copy import deepcopy
import json
import unittest

import deep256_arena_score as arena
import deep256_campaign as campaign
from deep256_panel import Invalid, digest


class _Render:
    def measure(self, body):
        return digest(['synthetic render', body]), 40


def _panel(manifest, seconds):
    def row(binding, tool=False):
        return dict(name='tool' if tool else binding['name'], prompt=binding['render'], request=binding['request'],
                    answer=digest(['synthetic answer', binding['name']]), finish='tool_calls' if tool else 'stop',
                    n=binding['n'], out=4, cached=0, thought=0, queue_s=0, ttft_s=.15,
                    visible_ttft_s=None if tool else .2, reply_s=.5,
                    native=dict(prompt_n=binding['n'], predicted_n=4, cache_n=0, prompt_ms=20, predicted_ms=300))

    cases = []
    for task, binding in zip(campaign.tasks(), manifest[1:23], strict=True):
        case = row(binding)
        case['native'].update(draft_n=3, draft_n_accepted=2)
        case.update(primary=True, holdout=True if campaign.checks(task) == 2 else None,
                    code='pass', verified=True, verdict_s=seconds)
        cases.append(case)
    return dict(warm=row(manifest[0]), cases=cases, tool=row(manifest[23], tool=True),
                tool_s=.75, wall_s=.75 + .25 + 22*seconds)


def _change_times(saved, start, times):
    for row, seconds in zip(saved['cases'][start:start+len(times)], times, strict=True):
        saved['wall_s'] += seconds-row['verdict_s']
        row['verdict_s'] = seconds


class ArenaScore(unittest.TestCase):
    def setUp(self):
        self.manifest = campaign.manifest(_Render())
        self.arms = {label: _panel(self.manifest, seconds)
                     for label, seconds in zip(arena.ORDER, (1., .8, .82, 1.02), strict=True)}
        self.startup = dict(A1=8., B1=7., B2=7.1, A2=7.)

    def score(self, *, timing=True):
        return arena.score(self.arms, self.manifest, self.startup, timing=timing)

    def test_group_rates_use_verdict_intervals_not_native_or_cold_wall(self):
        for row in self.arms['B1']['cases']:
            row['native']['predicted_ms'] = 400
        result = self.score()
        self.assertTrue(result['passed'])
        b = result['arms']['B1']
        self.assertAlmostEqual(b['groups']['repairs']['verdict_s'], 12.8)
        self.assertAlmostEqual(b['groups']['transfer']['verified_per_hour'], 4500)
        self.assertAlmostEqual(b['writers']['verified_per_hour'], 3600*22/(17.6+.25))
        self.assertAlmostEqual(b['writer_overhead_s'], .25)
        self.assertEqual(b['warm']['reply_s'], .5)
        self.assertEqual(b['tool_s'], .75)
        self.assertAlmostEqual(b['groups']['transfer']['native_decode_tps'], 10.)
        self.assertLess(b['groups']['transfer']['native_decode_tps'],
                        result['arms']['A1']['groups']['transfer']['native_decode_tps'])
        self.assertAlmostEqual(result['contrasts']['B1']['groups']['transfer']['ci95'][0], 1.25)

    def test_both_candidates_and_both_groups_must_beat_the_faster_stock(self):
        _change_times(self.arms['A2'], 16, [.9]*6)
        _change_times(self.arms['B2'], 16, [.88]*6)
        result = self.score()
        self.assertFalse(result['passed'])
        self.assertTrue(result['contrasts']['B1']['passed'])
        self.assertTrue(result['contrasts']['B2']['groups']['repairs']['passed'])
        transfer = result['contrasts']['B2']['groups']['transfer']
        self.assertAlmostEqual(transfer['ratio'], .9/.88)
        self.assertFalse(transfer['gates']['rate_gain'])

    def test_gain_above_drift_is_separate_from_five_percent(self):
        self.arms['A2'] = _panel(self.manifest, 1.2)
        self.arms['B1'] = _panel(self.manifest, .9)
        result = self.score()
        self.assertAlmostEqual(result['stock_drift']['groups']['transfer']['ratio'], 1.2)
        gates = result['contrasts']['B1']['groups']['transfer']['gates']
        self.assertTrue(gates['rate_gain'])
        self.assertTrue(gates['paired_lower_above_one'])
        self.assertFalse(gates['above_drift'])
        self.assertFalse(result['passed'])

    def test_cost_outliers_are_resampled_as_the_same_task_in_all_arms(self):
        for label, scale in (('A1', 1.), ('B1', .8), ('B2', .82), ('A2', 1.05)):
            _change_times(self.arms[label], 16, [scale]*5 + [10*scale])
        result = self.score()
        self.assertTrue(result['passed'])
        low, high = result['contrasts']['B1']['groups']['transfer']['ci95']
        self.assertAlmostEqual(low, 1.25)
        self.assertAlmostEqual(high, 1.25)

    def test_matched_resamples_can_reject_a_mean_win(self):
        _change_times(self.arms['B2'], 16, [.5]*5 + [3.1])
        result = self.score()
        transfer = result['contrasts']['B2']['groups']['transfer']
        self.assertTrue(transfer['gates']['rate_gain'])
        self.assertTrue(transfer['gates']['above_drift'])
        self.assertLess(transfer['ci95'][0], 1.)
        self.assertFalse(result['passed'])

    def test_zero_control_solves_cannot_supply_a_ratio(self):
        for saved in self.arms.values():
            for row in saved['cases'][16:]:
                row.update(primary=False, verified=False, code='mismatch')
        result = self.score()
        transfer = result['contrasts']['B1']['groups']['transfer']
        self.assertTrue(result['parity'])
        self.assertFalse(result['passed'])
        self.assertIsNone(transfer['ratio'])
        self.assertEqual(transfer['ci95'], [None, None])
        json.dumps(result, allow_nan=False)

    def test_ttft_and_startup_compare_against_faster_flanks(self):
        for label, ttft in (('A1', .19), ('A2', .10), ('B1', .104), ('B2', .10)):
            for row in self.arms[label]['cases']:
                row['ttft_s'] = ttft
        self.startup['B2'] = 7.22
        result = self.score()
        b1, b2 = (result['contrasts'][k] for k in ('B1', 'B2'))
        self.assertEqual(b1['gates'], dict(ttft=False, startup=True))
        self.assertEqual(b2['gates'], dict(ttft=True, startup=False))
        self.assertTrue(all(g['passed'] for b in (b1, b2) for g in b['groups'].values()))
        self.assertFalse(result['passed'])

    def test_tool_answers_and_exact_drafts_must_match_each_flank(self):
        self.arms['A2']['tool']['answer'] = digest('different synthetic tool digest')
        self.arms['B2']['cases'][-1]['native']['draft_n_accepted'] -= 1
        result = self.score()
        self.assertFalse(result['parity'])
        self.assertFalse(result['timing'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['stock_parity']['answer_changes'], 1)
        b1, b2 = (result['contrasts'][k]['parity'] for k in ('B1', 'B2'))
        self.assertTrue(b1['A1']['matched'])
        self.assertEqual(b1['A2']['answer_changes'], 1)
        self.assertEqual(b2['A1']['draft_changes'], 1)
        self.assertNotIn('stock_drift', result)
        self.assertNotIn('writer_wall_s', result['arms']['A1'])

    def test_equal_totals_do_not_hide_a_different_grade_or_a_lost_task(self):
        self.arms['A1']['cases'][-1].update(primary=False, verified=False, code='format')
        self.arms['A2']['cases'][-1].update(primary=False, verified=False, code='format')
        self.arms['B1']['cases'][-1].update(primary=False, verified=False, code='mismatch')
        self.arms['B2']['cases'][-2].update(primary=False, verified=False, code='format')
        result = self.score()
        self.assertFalse(result['parity'])
        self.assertFalse(result['timing'])
        b1 = result['contrasts']['B1']['parity']['A1']
        self.assertEqual((b1['grade_changes'], b1['lost_solves']), (1, 0))
        b2 = result['contrasts']['B2']['parity']['A2']
        self.assertEqual((b2['lost_solves'], b2['gained_solves']), (1, 1))

    def test_without_timing_only_counts_and_parity_survive(self):
        result = self.score(timing=False)
        self.assertTrue(result['parity'])
        self.assertFalse(result['timing'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['arms']['B1']['groups']['repairs']['verified'], 16)
        self.assertEqual(result['arms']['B1']['groups']['transfer']['drafts']['accepted'], 12)
        serialized = json.dumps(result, allow_nan=False)
        for key in ('startup_s', 'ttft_s', 'verdict_s', 'wall_s', 'reply_s', 'verified_per_hour',
                    'native_decode_tps', 'ratio', 'ci95'):
            self.assertNotIn(key, serialized)

    def test_malformed_receipts_cannot_be_scored(self):
        original = self.arms['B1']
        for bad in ('order', 'tool', 'warm', 'holdout', 'wall'):
            with self.subTest(bad=bad):
                saved = deepcopy(original)
                if bad == 'order':
                    saved['cases'][0], saved['cases'][1] = saved['cases'][1], saved['cases'][0]
                elif bad == 'tool':
                    saved['tool']['finish'] = 'stop'
                elif bad == 'warm':
                    saved['warm']['cached'] = 1
                elif bad == 'holdout':
                    required = next(r for r in saved['cases'] if r['holdout'] is True)
                    required['holdout'] = None
                else:
                    saved['wall_s'] -= 1.
                with self.assertRaises(Invalid):
                    arena.validate(saved, self.manifest)


if __name__ == '__main__':
    unittest.main()
