import copy
import json
import unittest

import deep256_forced_picks as picks
from deep256_panel import Invalid


TARGETS = [11] * 27 + [12, picks.END]


def line(pos, target, *, top=11, second=13, top_lp='-0.500000000',
         target_lp=None, extra='-3.000000000', without=None,
         p1='-0.500000', p2='-1.500000'):
    if target_lp is None:
        target_lp = top_lp if target == top else extra if target == picks.END else '-2.000000000'
    if without is None:
        without = 'nan' if target == picks.END else target_lp
    return f'{pos}\t{target}\t{target_lp}\t{top}\t{top_lp}\t{int(top == target)}\t{extra}\t{without}\t{top}:{p1}\t{second}:{p2}\n'


def logs(targets=TARGETS):
    rows = [line(i, t) for i, t in enumerate(targets)]
    return rows[:27], rows[27:]


def parsed(prompt=None, follow=None, targets=TARGETS):
    p, f = logs(targets)
    return picks.read_picks(''.join(p if prompt is None else prompt),
                            ''.join(f if follow is None else follow), targets=targets)


class ForcedPicks(unittest.TestCase):
    def test_comparison_and_private_labels(self):
        a = parsed()
        b = copy.deepcopy(a)
        b['rows'][7]['target_logp_nano'] -= 100000000
        b['rows'][27]['top1'] = 'a' * 64
        b['rows'][27]['forced_agrees'] = True
        result = picks.compare_picks({'A1': a, 'A2': a, 'B1': b, 'B2': b})
        self.assertEqual(result['repeatable'], {'A': True, 'B': True})
        self.assertEqual(result['comparisons']['A1_vs_B1']['prompt']['first_difference'], 7)
        self.assertEqual(result['comparisons']['A1_vs_B1']['first_completion']['first_by_field']['top1'], 27)
        self.assertIsNone(result['comparisons']['A1_vs_B1']['following_decode']['first_difference'])
        self.assertEqual(result['forced_agreement']['A1'], [False, False])
        self.assertEqual(result['forced_agreement']['B1'], [True, False])
        self.assertNotIn(a['rows'][0]['top1'], json.dumps(result))
        json.dumps(a, allow_nan=False)
        json.dumps(result, allow_nan=False)

    def test_expected_target_end_at_prompt_and_nan(self):
        targets = TARGETS.copy()
        targets[3] = picks.END
        p, f = logs(targets)
        p[4] = line(4, 11, top=picks.END, second=11, top_lp='-0.000000000',
                    target_lp='-1000.000000000', extra='-0.000000000',
                    without='nan', p1='-0.000000', p2='-1000.000000')
        value = parsed(p, f, targets)
        self.assertIsNone(value['rows'][3]['without_extra_logp_nano'])
        self.assertIsNone(value['rows'][4]['without_extra_logp_nano'])

    def test_repeat_drift_blocks_later_attribution_and_replay_rejects_bad_scores(self):
        a = parsed()
        b = copy.deepcopy(a)
        b['rows'][7]['target_logp_nano'] -= 500
        arms = dict(A1=a, A2=copy.deepcopy(a), B1=b, B2=b)
        self.assertEqual(picks.compare_picks(arms)['first_repeatable_position'], 7)
        arms['A2']['rows'][3]['gap_nano'] += 500
        self.assertIsNone(picks.compare_picks(arms)['first_repeatable_position'])
        for key, invalid in [('target_logp_nano', 1), ('forced_agrees', 0), ('top1', 'invalid'), ('gap_nano', -1)]:
            row = arms['A2']['rows'][0]
            prev, row[key] = row[key], invalid
            with self.assertRaises(Invalid):
                picks.compare_picks(arms)
            row[key] = prev

    def test_partial_sort_tie_may_reverse_lowest_id_top(self):
        p, f = logs()
        p[0] = line(0, 11, second=13, top_lp='-1.000000000', p1='-1.000000',
                    p2='-1.000000').replace('11:-1.000000\t13:-1.000000', '13:-1.000000\t11:-1.000000')
        self.assertTrue(parsed(p, f)['rows'][0]['forced_agrees'])

    def test_bad_rows_are_rejected(self):
        p, f = logs()
        changes = [
            (p, f[:-1]), (p + [p[-1]], f),
            ([p[0].replace('0\t', '1\t', 1)] + p[1:], f),
            ([p[0].replace('\t11\t', '\t12\t', 1)] + p[1:], f),
            ([p[0].replace('\t1\t-3.', '\t0\t-3.')] + p[1:], f),
            ([p[0].replace('13:-1.500000', '11:-1.500000')] + p[1:], f),
            ([p[0].replace('13:-1.500000', '248320:-1.500000')] + p[1:], f),
            ([p[0].replace('13:-1.500000', '13:-0.100000')] + p[1:], f),
            ([p[0].replace('13:-1.500000', '13:-0.500000')] + p[1:], f),
            ([p[0].replace('\t-0.500000000\t11:-0.500000', '\tnan\t11:-0.500000')] + p[1:], f),
            ([p[0].replace('-0.500000000', '-0.50000000', 1)] + p[1:], f),
            ([p[0].replace('-0.500000000', 'nan', 1)] + p[1:], f),
            ([p[0].replace('13:-1.500000', '13:-1.500000\textra')] + p[1:], f),
            (p, [f[0], f[1].replace('\tnan\t', '\t-1.000000000\t')]),
        ]
        for prompt, follow in changes:
            with self.subTest(prompt=prompt[0], n=len(follow)):
                with self.assertRaises(Invalid):
                    parsed(prompt, follow)
        with self.assertRaises(Invalid):
            picks.read_picks(''.join(p).rstrip('\n'), ''.join(f), targets=TARGETS)
        with self.assertRaises(Invalid):
            picks.read_picks('x' * 15000, ''.join(f), targets=TARGETS)

    def test_targets_and_arms_checked(self):
        for bad in (TARGETS[:-1], TARGETS[:-1] + [1], [True] + TARGETS[1:], [-1] + TARGETS[1:], [248320] + TARGETS[1:]):
            with self.subTest(bad=bad):
                with self.assertRaises(Invalid):
                    parsed(targets=bad)
        a = parsed()
        other = parsed(targets=[14] + TARGETS[1:])
        with self.assertRaises(Invalid):
            picks.compare_picks({'A1': a, 'A2': a, 'B1': other, 'B2': a})
        with self.assertRaises(Invalid):
            picks.compare_picks({'A1': a})


if __name__ == '__main__':
    unittest.main()
