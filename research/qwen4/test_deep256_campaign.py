import copy
import unittest
from unittest.mock import patch

import deep256_campaign as c
from deep256_campaign_profile import Profile
import deep256_panel as p


class Stream(unittest.TestCase):
    def setUp(self):
        self.body = c.off('word')
        self.row = dict(model=Profile.SOLO.model, usage=dict(prompt_tokens=5, completion_tokens=2,
                        completion_tokens_details={'reasoning_tokens': 0}, total_tokens=7),
                        timings=dict(prompt_n=5, cache_n=0, predicted_n=2), prompt_tokens=5, cached_tokens=0,
                        completion_tokens=2, content='OK', finish='stop', reasoning='', call_id='', tool_name='',
                        tool_args='', ttft_s=.01, visible_ttft_s=.01, wall_s=.1)

    def measure(self, body):
        return 'render', 5

    def test_bad_output_cannot_advance(self):
        self.assertEqual(c.validate(self.row, self.body, self), 'render')
        for change in ({'content': '<think>hidden</think>'}, {'reasoning': 'hidden'}, {'finish': 'length'},
                       {'tool_name': 'read_file'}, {'call_id': 'secret'}, {'model': 'qwen4-256k'},
                       {'cached_tokens': 1}, {'timings': dict(self.row['timings'], cache_n=1)},
                       {'usage': dict(self.row['usage'], completion_tokens_details={})}):
            with self.assertRaises(p.Invalid):
                c.validate(dict(self.row, **change), self.body, self)
        with self.assertRaises(p.Invalid):
            c.validate(self.row, dict(self.body, max_tokens=1), self)
        with self.assertRaises(p.Invalid):
            c.validate(self.row, self.body, self, profile=Profile.DUO)
        with self.assertRaises(p.Invalid):
            p.native_counts(dict(self.row['usage'], prompt_tokens=131071, total_tokens=131073),
                            dict(self.row['timings'], prompt_n=131071), profile=Profile.QUAD)

    def test_low_requires_accounted_nonempty_reasoning(self):
        body = dict(self.body, reasoning_budget_tokens=128, reasoning_effort='low')
        del body['chat_template_kwargs']
        with self.assertRaises(p.Invalid):
            c.validate(self.row, body, self, low=True)
        self.row['usage']['completion_tokens_details']['reasoning_tokens'] = 1
        self.row['reasoning'] = 'private-thought'
        self.assertEqual(c.validate(self.row, body, self, low=True), 'render')
        self.assertNotIn('private-thought', str(c.sample('abc', body, self.row, 'render')))
        with self.assertRaises(p.Invalid):
            c.validate(dict(self.row, reasoning=' '), body, self, low=True)
        with self.assertRaises(p.Invalid):
            c.validate(self.row, dict(body, chat_template_kwargs={}), self, low=True)

    def test_only_exact_policy_tool(self):
        row = dict(self.row, finish='tool_calls', content='', tool_name='read_file', tool_args='{"path":"policy.txt"}',
                   call_id='private-id')
        c.validate(row, c.tool_body(), self)
        with self.assertRaises(p.Invalid):
            c.validate(dict(row, tool_args='{"path":"other"}'), c.tool_body(), self)
        self.assertNotIn('private-id', str(c.sample('tool', c.tool_body(), row, 'render')))

    def test_holdout_failure_is_not_retry_feedback(self):
        task = next(iter(c.audit.suites()[0].values())).task
        with patch.object(c.repairs, 'grade', return_value=dict(ok=True, reason='')), \
             patch.object(c.audit, 'check', return_value=dict(ok=False, reason='private')):
            verdict = c.grade(task, 'submission')
        self.assertTrue(verdict['ok'])
        self.assertFalse(verdict['verified'])
        self.assertEqual((verdict['reason'], verdict['code']), ('', 'holdout'))


class Rates(unittest.TestCase):
    def arm(self, seconds, solved=12):
        def case(name, ok):
            return dict(name=name, verified=ok, code='pass' if ok else 'mismatch', holdout=None,
                        finish='stop', request='r', prompt='k', answer='a', cached=0, thought=0, n=5, out=1,
                        native={}, verdict_s=seconds, queue_s=0, reply_s=seconds*.8, ttft_s=.1, visible_ttft_s=.1)
        rows = [case(t.name, i < solved) for i, t in enumerate(c.tasks())]
        return dict(cases=rows, wall_s=seconds*23, tool=case('tool', True))

    def test_faster_control_reselected_and_fixed_tool_charged_once(self):
        arms = [self.arm(1.05), self.arm(.90), self.arm(1)]
        result = c.compare(arms)
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['ci95'][0], 1/.90)
        self.assertAlmostEqual(result['drift'], 1.05)
        arms[1]['cases'][0]['cached'] = 12
        self.assertFalse(c.compare(arms)['passed'])
        arms[1]['cases'][0]['cached'] = 0
        arms[2]['cases'][0]['answer'] = 'other'
        self.assertIn('unstable controls', c.compare(arms)['reasons'])

    def test_unmatched_and_unaccounted_time(self):
        arms = [self.arm(1), self.arm(.9), self.arm(1)]
        for rows in [arms[1]['cases'][:-1], list(reversed(arms[1]['cases'])), [arms[1]['cases'][0]]*22]:
            bad = copy.deepcopy(arms)
            bad[1]['cases'] = rows
            with self.assertRaises(p.Invalid):
                c.compare(bad)
        with self.assertRaises(p.Invalid):
            c.compare(arms, batches=[[(2, 1)]*3]*6, fixed=[0]*3)
        with self.assertRaises(p.Invalid):
            c.bootstrap([[(2, 1)]*3]*5)

    def test_zero_solve_clusters_do_not_disappear_from_resampling(self):
        waves = [[(n, 1.), (n, .75), (n, 1.)] for n in (3, 3, 0, 0, 0, 0)]
        self.assertEqual(c.bootstrap(waves), [None, None])

    def test_quality_cannot_mask_tail_or_unchanged_writer_regressions(self):
        arms = [self.arm(1), self.arm(.9, 14), self.arm(1)]
        for row in arms[1]['cases'][:2]:
            row['verdict_s'] = 1.05
        result = c.compare(arms, lossless=False, width=True)
        self.assertFalse(result['quality'] or result['passed'])
        self.assertIn('release-to-verdict tail regression', result['reasons'])
        arms[1] = self.arm(.9, 14)
        for i, row in enumerate(arms[1]['cases']):
            if i < 10:
                row['visible_ttft_s'] = .2
            else:
                row['answer'] = 'changed'
        result = c.compare(arms, lossless=False, width=True)
        self.assertFalse(result['quality'] or result['passed'])
        self.assertIn('unchanged writer latency regression', result['reasons'])

    def test_flat_noisy_zero_and_quality(self):
        for durations in ((1, 1, 1), (1.2, .92, 1), (1, .96, 1)):
            self.assertFalse(c.compare([self.arm(t) for t in durations])['passed'])
        self.assertFalse(c.compare([self.arm(1, 0)]*3)['passed'])
        exact = c.compare([self.arm(1.05), self.arm(1), self.arm(1.05)])
        self.assertTrue(exact['passed'])
        quality = c.compare([self.arm(1), self.arm(1.2, 14), self.arm(1)], lossless=False)
        self.assertTrue(quality['quality'])
        self.assertFalse(quality['passed'])
        lost = c.compare([self.arm(1), self.arm(.5, 11), self.arm(1)], lossless=False)
        self.assertFalse(lost['passed'])
        self.assertEqual(lost['lost'], [c.tasks()[11].name])
