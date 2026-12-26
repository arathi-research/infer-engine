import unittest
from unittest.mock import patch

import deep256_campaign as c
import deep256_campaign_guard as guard
import deep256_campaign_mtp as mtp
from deep256_campaign_profile import Profile
from deep256_panel import Invalid


class Recipes(unittest.TestCase):
    def setUp(self):
        self.stock = dict(model_name=Profile.SOLO.model, parallel=1, auto_strata_prefix=False, mtp=True,
                          drafting='mtp', host='127.0.0.1', port=8080, extra_env={}, exe='engine',
                          args=['--max-context', '262144', '--kv', 'k8v4', '--vram-reserve-mib', '2048',
                                '--pool-workers', '13', '--mtp', 'head', '--spec', '4', '--spec-min-p', '0.5'])

    def test_isolate_mtp_without_silent_lookup_or_live_profile_relaxation(self):
        baseline = Profile.SOLO.argv(self.stock)
        plan = mtp.prepare(self.stock)
        self.assertEqual(plan['commands']['S'], baseline)
        self.assertEqual(plan['commands']['M'], baseline[:-2]+['--suffix-draft', '0']+baseline[-2:])
        self.assertEqual(plan['commands']['N'], baseline[:-8]+['--spec', '4', '--suffix-draft', '0']+baseline[-2:])
        plain = mtp._Worker(self.stock, 'N')
        self.assertFalse(plain.cfg['mtp'])
        self.assertEqual(plain.cfg['drafting'], 'off')
        self.assertEqual(plain.slots([dict(n_ctx=262144, id=0, is_processing=True)]), [0])
        with self.assertRaises(RuntimeError):
            Profile.SOLO.argv(plain.cfg)
        with self.assertRaises(Invalid):
            plain.argv(dict(plain.cfg, args=plain.cfg['args'][:-2]))
        self.assertEqual(Profile.SOLO.argv(self.stock), baseline)

    def test_uncontrolled_sources_and_overrides_rejected(self):
        for extra in ('--lookup-chain', '--suffix-draft', '--draft-model', '--mtp-q4'):
            with self.subTest(extra=extra), self.assertRaises(Invalid):
                mtp.prepare(dict(self.stock, args=[extra, '1', *self.stock['args']]))
        with self.assertRaises(Invalid):
            mtp.prepare(dict(self.stock, extra_env={'STRATA_SPEC_TRACE': 'trace'}))

    def test_each_remaining_schedule_protects_the_last_two_checks(self):
        plan = mtp.prepare(self.stock)
        remaining = plan['remaining_s']
        self.assertGreater(guard.limit(guard.STUDY)-guard.RESERVE, plan['minimum_s'])
        self.assertEqual(plan['minimum_s']-remaining[0], 20)
        self.assertEqual([x-y for x, y in zip(remaining, remaining[1:])], [85, 85, 105, 105, 85])
        self.assertEqual(remaining[-1], 85+2*c.CHECK_SECONDS)


class Serial(unittest.TestCase):
    def measure(self, body):
        return c.p.digest(body), 10

    def setUp(self):
        self.manifest = c.manifest(self)
        self.rows, self.sent = [], []

    def response(self, body, *, check):
        check()
        self.sent.append(body)
        tool = 'tools' in body
        return dict(model=Profile.SOLO.model, prompt_tokens=10, cached_tokens=0, completion_tokens=2,
                    usage=dict(prompt_tokens=10, completion_tokens=2, total_tokens=12,
                               completion_tokens_details={'reasoning_tokens': 0}),
                    timings=dict(prompt_n=10, predicted_n=2, cache_n=0), reasoning='',
                    finish='tool_calls' if tool else 'stop', content='' if tool else 'OK',
                    tool_name='read_file' if tool else '', tool_args='{"path":"policy.txt"}' if tool else '',
                    call_id='private' if tool else '', ttft_s=.01,
                    visible_ttft_s=None if tool else .01, wall_s=.02)

    def test_stop_with_bounded_metadata_before_grading_length_or_reuse(self):
        for changes in (dict(finish='length', content='ungraded reply'),
                        dict(cached_tokens=1, timings=dict(prompt_n=9, predicted_n=2, cache_n=1))):
            self.rows.clear()
            self.sent.clear()
            def chat(*args, **kwargs):
                row = self.response(*args, **kwargs)
                return row if len(self.sent) == 1 else dict(row, **changes)
            with patch.object(c, 'grade') as grader, self.assertRaises(Invalid):
                mtp._measure(chat, lambda: 300, self.rows.append, None, None, fixtures=self, manifest=self.manifest)
            grader.assert_not_called()
            self.assertEqual(len(self.sent), 2)
            self.assertEqual(self.rows[-1]['event'], 'invalid_output')
            self.assertNotIn('content', self.rows[-1])

    def test_no_retry_or_dropped_primary_or_holdout_failures(self):
        def grade(task, text):
            independent = False if c.checks(task) == 2 else None
            passed = task != c.tasks()[0]
            return dict(ok=passed, verified=passed and independent is None, holdout=independent,
                        code='mismatch' if not passed else 'holdout' if independent is False else 'pass')
        with patch.object(c, 'grade', side_effect=grade):
            result = mtp._measure(self.response, lambda: 300, self.rows.append, None, None,
                                  fixtures=self, manifest=self.manifest)
        self.assertEqual([c.p.digest(b) for b in self.sent], [b['request'] for b in self.manifest[:-1]])
        self.assertEqual([x['name'] for x in result['cases'] if not x['verified']],
                         [c.tasks()[0].name, *[t.name for t in c.tasks() if c.checks(t) == 2]])
        self.assertEqual(self.rows, [result['warm'], *result['cases'], result['tool']])
        self.assertNotIn('private', str(self.rows))

    def test_checker_reserve_before_and_during_send(self):
        def send(budget):
            return mtp._send(self.response, budget, self.rows.append, self, 'warm', c.off('Reply with exactly OK.', 32),
                             self.manifest[0], 6, 120)
        with self.assertRaisesRegex(Invalid, 'insufficient request'):
            send(lambda: 126)
        self.assertEqual(self.sent, [])
        with self.assertRaisesRegex(Invalid, 'grading reserve'):
            send(iter([200, 120]).__next__)
        self.assertEqual(self.sent, [])


if __name__ == '__main__':
    unittest.main()
