import json
import math
import unittest

from deep256_lazy_score import score
from deep256_panel import Invalid


def _call(role):
    return dict(role=role, end='stop', cap=768, n=100, cached=20, out=2,
                answer=('a' if role == 'writer' else 'b') * 64, seconds=4 if role == 'writer' else 3)


def _bundle():
    names = [f'private-task-{i}' for i in range(22)]
    manifest = [dict(name=n) for n in ('warm', *names, 'tool0', 'tool1')]
    full, direct = {}, {}
    for arm in ('A1', 'A2'):
        hidden = {n: [dict(answer='a' * 64, ok=True)] for n in names[:4]}
        full[arm] = dict(holdouts=hidden)
        for group, order in (('repairs', names[:16]), ('transfer', names[16:])):
            rows = [dict(name=n, mode='direct', seconds=10, calls=[_call('writer')],
                         checks=[dict(ok=True, seconds=1)]) for n in order]
            full[arm][group] = dict(rows=rows, summary=dict(seconds=10 * len(rows) + 7))
        cases = [dict(name=n, primary=True, holdout=True if n in hidden else None, verified=True,
                      finish='stop', n=20, cached=0, out=2, verdict_s=1) for n in names]
        direct[arm] = dict(cases=cases, wall_s=30, tool_s=3)
    return dict(full=full, direct=direct, direct_plan=dict(cases=manifest))


def _retry(row, ok):
    row['checks'][0]['ok'] = False
    row['checks'].append(dict(ok=ok, seconds=1))
    row['calls'].append(_call('retry'))


class LazyScore(unittest.TestCase):
    def test_unassigned_once_per_repository_and_full_residual_only_on_use(self):
        bundle = _bundle()
        for i in (0, 1):
            bundle['direct']['A1']['cases'][i].update(primary=False, verified=False)
        result = score(bundle)
        self.assertTrue(result['advance'])
        self.assertNotIn('private-task-', json.dumps(result, allow_nan=False))
        repairs, transfer = (result['repositories'][k] for k in ('repairs', 'transfer'))
        direct = repairs['direct_only']['A1']
        self.assertEqual((direct['solved'], direct['losses'], direct['seconds'], direct['tokens']), (14, 2, 21, 320))
        pair = repairs['pairs']['direct_A1_full_A2']
        self.assertEqual((pair['fallbacks'], pair['rescues'], pair['losses']), (2, 2, 0))
        self.assertEqual((pair['seconds'], pair['tokens']), (21 + 20 + 7, 320 + 200))
        self.assertEqual(repairs['ranges']['seconds'], [21, 48])
        self.assertEqual(transfer['pairs']['direct_A1_full_A2']['seconds'], 6 + 5)
        self.assertEqual(transfer['stock']['A2']['seconds'], 60 + 7)

    def test_feedback_success_cannot_rescue_one_failing_pair(self):
        bundle = _bundle()
        bundle['direct']['A2']['cases'][16].update(primary=False, verified=False)
        _retry(bundle['full']['A1']['transfer']['rows'][0], True)
        result = score(bundle)
        self.assertFalse(result['advance'])
        self.assertTrue(result['repositories']['repairs']['advance'])
        repo = result['repositories']['transfer']
        self.assertEqual(repo['stock']['A1']['tokens'], 7 * 80)
        self.assertEqual([k for k, v in repo['pairs'].items() if not v['advance']], ['direct_A2_full_A1'])
        pair = repo['pairs']['direct_A2_full_A1']
        self.assertEqual((pair['solved'], pair['losses'], pair['rescues']), (5, 1, 0))
        self.assertEqual((pair['seconds'], pair['tokens']), (11 + 10 - 3 - 1 + 7, 120 + 100))
        self.assertAlmostEqual(pair['recovery_budget_s'], 67 / 1.10 - 24)
        self.assertEqual(pair['recovery_budget_tokens'], 360 - 220)

    def test_identity_swap_and_asymmetric_hidden_verdicts(self):
        bundle = _bundle()
        cases = bundle['direct']['A1']['cases']
        cases[1].update(holdout=False, verified=False)
        for panel in bundle['full'].values():
            panel['holdouts'][cases[0]['name']][0]['ok'] = False
        repo = score(bundle)['repositories']['repairs']
        pair = repo['pairs']['direct_A1_full_A1']
        self.assertEqual(pair['solved'], repo['stock']['A1']['solved'])
        self.assertEqual((pair['losses'], pair['gains'], pair['fallbacks']), (1, 1, 0))
        self.assertFalse(repo['advance'])
        # A2 alone verifies the first task. A routed A1 writer passes primary but not its holdout.
        bundle['full']['A2']['holdouts'][cases[0]['name']][0]['ok'] = True
        cases[0].update(primary=False, verified=False)
        repo = score(bundle)['repositories']['repairs']
        self.assertEqual(repo['stock_union_solved'], 16)
        self.assertEqual(repo['pairs']['direct_A1_full_A1']['losses'], 2)
        self.assertEqual(repo['pairs']['direct_A1_full_A2']['losses'], 1)

    def test_inclusive_gates_and_different_strongest_controls(self):
        bundle = _bundle()
        for panel in bundle['direct'].values():
            for case in panel['cases']:
                case.update(n=60, verdict_s=10)
            panel['wall_s'] = 223
        for panel in bundle['full'].values():
            panel['repairs']['summary']['seconds'] = 176
            panel['transfer']['summary']['seconds'] = 66
        self.assertTrue(score(bundle)['advance'])  # 25% fewer, exactly 10% more verified/hour.
        # A1 is faster in seconds but solves less per hour; only A1 has a cheaper token bill.
        first = bundle['full']['A1']['repairs']
        first['summary']['seconds'] = 170
        first['rows'][0]['calls'][0]['cached'] += 1
        bundle['full']['A1']['holdouts'][first['rows'][0]['name']][0]['ok'] = False
        bundle['full']['A2']['repairs']['summary']['seconds'] = 175
        repo = score(bundle)['repositories']['repairs']
        self.assertAlmostEqual(repo['best_stock_verified_per_hour'], 3600 * 16 / 175)
        for pair in repo['pairs'].values():
            self.assertEqual(pair['gates'], dict(no_loss=True, tokens=False, rate=False))
            self.assertAlmostEqual(pair['rate_gain'], 175 / 160 - 1)
            self.assertAlmostEqual(pair['token_saving'], 1 - 960 / 1279)

    def test_negative_changes_are_not_clipped(self):
        bundle = _bundle()
        panel = bundle['direct']['A2']
        panel['wall_s'] += 100
        for case in panel['cases'][16:]:
            case['n'] = 100
        repo = score(bundle)['repositories']['transfer']
        pair = repo['pairs']['direct_A2_full_A2']
        self.assertAlmostEqual(pair['token_saving'], -.25)
        self.assertAlmostEqual(pair['rate_gain'], 67 / 111 - 1)

    def test_no_eager_solves_is_not_a_rate_baseline(self):
        bundle = _bundle()
        for panel in bundle['full'].values():
            for row in panel['transfer']['rows']:
                _retry(row, False)
        with self.assertRaises(Invalid):
            score(bundle)

    def test_missing_mixed_duplicate_or_reordered_rows(self):
        for change in ('missing', 'mixed', 'duplicate', 'all_reordered'):
            with self.subTest(change=change), self.assertRaises(Invalid):
                bundle = _bundle()
                rows = bundle['full']['A1']['repairs']['rows']
                if change == 'missing':
                    rows.pop()
                elif change == 'mixed':
                    rows[0] = bundle['full']['A1']['transfer']['rows'][0]
                elif change == 'duplicate':
                    rows[1] = rows[0]
                else:
                    for arm in ('A1', 'A2'):
                        for batch in (bundle['direct'][arm]['cases'], bundle['full'][arm]['repairs']['rows']):
                            batch[0], batch[1] = batch[1], batch[0]
                score(bundle)

    def test_invalid_clocks_do_not_rank(self):
        for bad in (math.inf, math.nan, False, 0, -1):
            bundle = _bundle()
            panel = bundle['direct']['A2']
            group = bundle['full']['A1']['transfer']
            for row, key in ((panel, 'wall_s'), (panel, 'tool_s'), (panel['cases'][0], 'verdict_s'),
                             (group['summary'], 'seconds'), (group['rows'][0], 'seconds')):
                original, row[key] = row[key], bad
                with self.subTest(field=key, bad=bad), self.assertRaises(Invalid):
                    score(bundle)
                row[key] = original
        for field in ('wall_s', 'seconds'):
            bundle = _bundle()
            if field == 'wall_s':
                bundle['direct']['A1']['wall_s'] = 24
            else:
                bundle['full']['A2']['repairs']['summary']['seconds'] = 159
            with self.assertRaises(Invalid):
                score(bundle)


if __name__ == '__main__':
    unittest.main()
