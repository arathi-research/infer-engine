"""Portable revision receipt replay and stronger-control comparisons."""
from copy import deepcopy
import json
import unittest

from deep256_panel import Invalid, digest
import deep256_repair_power as power
import deep256_repairs as repairs
import deep256_revision_score as score
from test_deep256_revision_panel import synthetic_arm


class RevisionScore(unittest.TestCase):
    def setUp(self):
        groups = power.suites()
        self.names = [r.primary.task.name for r in groups['fulfillment']]
        failures = {(group[0].primary.task.name, role): (repairs.MISMATCH, True)
                    for group in groups.values() for role in ('short', 'full', 'fresh_full', 'feedback_short')}
        left, self.bindings, self.cases = synthetic_arm('S1', failures)
        right, _, _ = synthetic_arm('S2', failures)
        self.arms = dict(S1=left, S2=right)

    def result(self):
        return score.score(self.arms, self.bindings, self.cases)

    def row(self, role, index=0, label='S1'):
        return next(r for r in self.arms[label]['rows'] if r['name'] == self.names[index] and r['role'] == role)

    def test_only_own_attempts_charged_and_only_b_decides(self):
        # Distinct failed submissions can legitimately produce identical retries.
        self.row('feedback_short')['answer'] = self.row('fresh_full')['answer']
        result = self.result()
        self.assertTrue(result['passed'])
        self.assertEqual(result['policy_passed'], dict(fresh_full=False, feedback_full=True, feedback_short=False))
        public = json.dumps(result, allow_nan=False)
        self.assertNotIn(self.names[0], public)
        self.assertNotIn(self.row('full')['answer'], public)
        arm = result['domains']['fulfillment']['arms']['S1']
        self.assertEqual(arm['eager_retry']['retries'], 1)
        self.assertEqual(arm['feedback_short']['verified'], 5)
        self.assertEqual(arm['feedback_short']['independent'], 6)
        b = arm['feedback_full']
        paid = [self.row('short', i) for i in range(6)] + [self.row('feedback_full')]
        self.assertEqual((b['calls'], b['first']['primary'], b['verified']), (7, 5, 6))
        for total, field in (('prompt', 'n'), ('output', 'out'), ('verdict_s', 'verdict_s')):
            self.assertEqual(b[total], sum(r[field] for r in paid))
        self.assertEqual(b['verified_per_hour'], 3600*6/b['verdict_s'])
        physical = result['physical']['S1']
        self.assertEqual(physical['calls'], 32)
        observed = self.arms['S1']
        self.assertEqual(physical['overhead_s'], observed['wall_s'] - sum(
            r['verdict_s'] for r in observed['rows'][1:-1]))

    def test_physical_walls_share_one_budget_and_cover_all_attempts(self):
        for saved in self.arms.values():
            graded = saved['rows'][1:-1]
            for row in graded:
                seconds = 5 if row['role'] in ('short', 'feedback_short') else 10
                row.update(reply_s=seconds-.25, verdict_s=seconds)
            saved['wall_s'] = sum(row['verdict_s'] for row in graded) + 1
        result = self.result()
        self.assertTrue(result['passed'])
        self.assertGreater(result['physical']['S1']['wall_s'], 200)
        self.assertEqual(result['physical']['S1']['overhead_s'], 1)
        self.arms['S2']['wall_s'] += 100  # Each arm fits separately, but not together.
        score.validate(self.arms['S2'], self.bindings, self.cases)
        with self.assertRaises(Invalid):
            self.result()
        self.arms['S2']['wall_s'] -= 102  # Aggregate fits; this start no longer covers its work.
        with self.assertRaises(Invalid):
            self.result()

    def test_hidden_only_failure_never_retries_and_equal_totals_can_lose_a_fix(self):
        for label, index in (('S1', 1), ('S2', 2)):
            for role in ('short', 'full'):
                self.row(role, index, label).update(holdout=False, verified=False, answer=digest([label, role]))
        result = self.result()
        self.assertFalse(result['passed'])
        domain = result['domains']['fulfillment']
        b = domain['arms']['S1']['feedback_full']
        self.assertEqual((b['primary'], b['independent'], b['verified'], b['retries']), (6, 5, 5, 1))
        pair = domain['comparisons']['feedback_full']['S1']
        self.assertTrue(pair['same_start'])
        self.assertFalse(pair['stronger_eager'])
        cross = pair['against']['S2']
        self.assertEqual((cross['lost'], cross['gained']), (1, 1))
        self.assertFalse(cross['gates']['no_verified_loss'])
        self.assertEqual(domain['drift']['eager_retry']['independent_changed'], 2)
        # A fabricated fallback after a hidden-only failure cannot be scored.
        rows = self.arms['S1']['rows']
        rows.insert(rows.index(self.row('short', 1))+1, dict(self.row('fresh_full'), name=self.names[1]))
        with self.assertRaises(Invalid):
            self.result()

    def test_zero_reference_is_not_a_win(self):
        for index in range(6):
            self.row('full' if index else 'eager_retry', index, 'S2').update(holdout=False, verified=False)
        result = self.result()
        self.assertFalse(result['passed'])
        pair = result['domains']['fulfillment']['comparisons']['feedback_full']['S1']['against']['S2']
        self.assertIsNone(pair['rate_gain'])
        self.assertFalse(pair['gates']['positive_eager'])
        json.dumps(result, allow_nan=False)

    def test_unexercised_feedback_is_not_a_lost_fix(self):
        self.arms['S1'], _, _ = synthetic_arm('S1')
        result = self.result()
        self.assertFalse(result['passed'])
        pair = result['domains']['metering']['comparisons']['feedback_full']['S1']['against']['S2']
        self.assertTrue(pair['gates']['no_verified_loss'])
        self.assertFalse(pair['gates']['short_failure_exposed'])

    def test_cross_start_timing_and_signed_gate_boundaries(self):
        # Keep identical solves but make S1's trial slower than the S2 reference.
        self.row('feedback_full')['verdict_s'] += 10
        self.arms['S1']['wall_s'] += 10
        for i in range(6):
            self.row('full', i)['verdict_s'] += 3
        self.arms['S1']['wall_s'] += 18
        pair = self.result()['domains']['fulfillment']['comparisons']['feedback_full']['S1']
        self.assertTrue(pair['same_start'])
        self.assertLess(pair['against']['S2']['rate_gain'], 0)
        self.assertFalse(pair['stronger_eager'])
        final = {r['name']: r for r in (self.row('short', 1), self.row('short', 2))}
        reference = dict(verified=2, prompt=100, verdict_s=11, retries=0)
        trial = dict(verified=2, prompt=75, verdict_s=10, retries=1)
        self.assertTrue(score._contrast((reference, final), (trial, final))['passed'])
        trial.update(prompt=125, verdict_s=20)
        loss = score._contrast((reference, final), (trial, final))
        self.assertEqual(loss['prompt_saving'], -.25)
        self.assertFalse(loss['gates']['input_saving'])
        self.assertFalse(loss['gates']['rate_gain'])

    def test_rejects_reordered_missing_or_fabricated_revision(self):
        saved = self.arms['S1']
        position = saved['rows'].index(self.row('feedback_full'))
        for change in ('swap', 'missing', 'extra', 'wrong_prior', 'fresh_parent', 'alias', 'wrong_context'):
            with self.subTest(change=change), self.assertRaises(Invalid):
                broken = deepcopy(saved)
                rows = broken['rows']
                fresh, full, short = rows[position-1:position+2]
                if change == 'swap':
                    rows[position], rows[position+1] = short, full
                elif change == 'missing':
                    rows.pop(position)
                elif change == 'extra':
                    rows.insert(position, full)
                elif change == 'wrong_prior':
                    full['prior'] = self.row('full')['answer']
                elif change == 'fresh_parent':
                    fresh['prior'] = full['prior']
                elif change == 'alias':
                    full['request'] = fresh['request']
                else:
                    full['n'] = full['native']['prompt_n'] = short['n']
                score.validate(broken, self.bindings, self.cases)

    def test_repeated_feedback_binds_public_reason_request_and_render(self):
        for row, key, value in ((self.row('short'), 'reason', repairs.FAILURES['exception']),
                                (self.row('feedback_full'), 'request', digest('other request')),
                                (self.row('feedback_short'), 'prompt', digest('other render'))):
            with self.subTest(key=key):
                before = row[key]
                row[key] = value
                with self.assertRaises(Invalid):
                    self.result()
                row[key] = before

    def test_rejects_drift_even_outside_primary_path(self):
        saved = self.arms['S2']
        row = self.row('feedback_short', label='S2')
        for obj, key, value in ((row, 'verified', 0), (row, 'reason', 'unexpected'), (row, 'thought', False),
                                (row, 'reason', 'Return just one python fenced code block.'),
                                (row, 'cached', 1), (row, 'verdict_s', float('nan')),
                                (row['native'], 'predicted_n', True), (row['native'], 'draft_n_accepted', 4),
                                (saved, 'wall_s', 1), (saved['rows'][0], 'finish', 'length'),
                                (saved['rows'][-1], 'request', digest('wrong tool')),
                                (self.bindings['metering'][0]['full'], 'request', digest('wrong full'))):
            with self.subTest(key=key):
                before = obj[key]
                obj[key] = value
                with self.assertRaises(Invalid):
                    score.validate(saved, self.bindings, self.cases)
                obj[key] = before


if __name__ == '__main__':
    unittest.main()
