import copy
import json
import unittest
from unittest.mock import patch

import deep256_campaign as campaign
import deep256_campaign_mtp as mtp
import deep256_cta_panel as cta
import deep256_panel as p


class Fixtures:
    def __init__(self):
        self.frozen = False
        self.seed_calls = []

    def needle(self, target, tag, *, checkpoint=False):
        self.seed_calls.append((target, tag, checkpoint))
        return p._body([p._user('synthetic archive')], 128, checkpoint=checkpoint), 'KEY ONE TWO'

    def measure(self, body):
        history = body['messages']
        long = history[0]['content'] == 'synthetic archive'
        if long and self.frozen:
            raise AssertionError('long render attempted inside worker')
        n = (240384 if len(history) == 1 else 240384 + len(history[-1]['content'])//4) if long else 128
        return p.digest([history, body.get('tools')]), n


class PortablePanel:
    def __init__(self):
        self.fixtures = Fixtures()
        self.manifest = campaign.manifest(self.fixtures)
        self.long_manifest = cta.long_manifest(self.fixtures)
        self.bindings = {b['request']: b for b in self.manifest + self.long_manifest}
        self.fixtures.frozen = True
        self.requests = []
        self.emitted = []
        self.elapsed = 100.0

    def now(self):
        return self.elapsed

    def chat(self, body, *, check, overrun=False):
        self.requests.append(body)
        binding = self.bindings[p.digest(body)]
        name, n = binding['name'], binding['n']
        limit = check()
        if overrun and name == 'seed':
            self.elapsed += limit + 1
        else:
            self.elapsed += 2
        tool = name == 'tool0'
        out = 20
        cached = 240000 if name.startswith('long-') else 0
        text = {'warm': 'OK', 'seed': 'KEY ONE TWO', 'tool0': ''}.get(name, 'fixture reply')
        native = dict(prompt_n=n-cached, predicted_n=out, cache_n=cached, prompt_ms=250., predicted_ms=1000.,
                      predicted_per_second=float(out), prompt_per_second=4.*(n-cached))
        if name not in ('warm', 'tool0', 'seed'):
            native.update(draft_n=16, draft_n_accepted=8)
        return dict(model=campaign.Profile.SOLO.model, content=text, reasoning='',
                    tool_name='read_file' if tool else '', tool_args='{"path":"policy.txt"}' if tool else '',
                    call_id='test' if tool else '', finish='tool_calls' if tool else 'stop',
                    prompt_tokens=n, completion_tokens=out, cached_tokens=cached, timings=native, ttft_s=.5,
                    visible_ttft_s=None if tool else .5, wall_s=2., decode_s=1., wall_decode_tps=out-1.,
                    usage=dict(prompt_tokens=n, completion_tokens=out, total_tokens=n+out,
                               completion_tokens_details={'reasoning_tokens': 0}))

    def grade(self, task, _text):
        self.elapsed += .25
        return dict(ok=True, verified=True, holdout=True if campaign.checks(task) == 2 else None, code='pass')

    def measure(self, *, overrun=False, long_work_s=1000):
        deadline = None

        def emit(row):
            nonlocal deadline
            if row['name'] == 'tool':
                deadline = self.now()+long_work_s
            self.emitted.append(row)

        def budget():
            return 1000 if deadline is None else deadline-self.now()

        with patch.object(cta, 'now', self.now), patch.object(mtp, 'now', self.now), patch.object(
                campaign, 'grade', self.grade):
            return cta.measure(lambda b, **kwargs: self.chat(b, overrun=overrun, **kwargs),
                               budget, emit, None, None, fixtures=self.fixtures,
                               manifest=self.manifest, long_manifest=self.long_manifest)


def faster(panel):
    p = copy.deepcopy(panel)
    for key in ('tool_s', 'wall_s', 'long_wall_s'):
        p[key] *= .8
    for row in cta.rows(p):
        for key in ('ttft_s', 'visible_ttft_s', 'reply_s', 'verdict_s', 'decode_s'):
            if row.get(key) is not None:
                row[key] *= .8
        for key in ('prompt_ms', 'predicted_ms'):
            row['native'][key] *= .8
        if 'wall_decode_tps' in row:
            row['wall_decode_tps'] /= .8
        for key in ('prompt_per_second', 'predicted_per_second'):
            row['native'][key] /= .8
    return p


class CTAPanelTest(unittest.TestCase):
    def setUp(self):
        self.fixture = PortablePanel()
        baseline = self.fixture.measure()
        self.panels = {k: (faster(baseline) if k.startswith('B') else copy.deepcopy(baseline)) for k in cta.ORDER}

    def score(self):
        return cta.score(self.panels, self.fixture.manifest, self.fixture.long_manifest)

    def test_exact_sibling_history_and_sealed_receipts(self):
        f = self.fixture
        self.assertEqual(f.fixtures.seed_calls, [(240384, 'cta-engine', True)] * 2)
        seed, *continuations = f.requests[24:]
        self.assertFalse(seed['cache_prompt'])
        self.assertTrue(seed['strata_checkpoint'])
        self.assertEqual(len(f.emitted), 31)
        self.assertEqual(f.emitted, cta.rows(self.panels['A1']))
        for body, task, row in zip(continuations, campaign.tasks()[-6:], f.emitted[25:], strict=True):
            self.assertTrue(body['cache_prompt'])
            self.assertFalse(body['strata_checkpoint'])
            self.assertEqual(body['seed'], 173)
            self.assertEqual(body['temperature'], 0)
            self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': False})
            self.assertEqual(body['messages'], [*seed['messages'], p.message('assistant', 'KEY ONE TWO'),
                                                p._user(task.prompt)])
            self.assertGreaterEqual(row['cached'], 220000)
            self.assertTrue(row['verified'])
        receipt = json.dumps([f.long_manifest, self.panels['A1']], allow_nan=False)
        self.assertNotIn('KEY ONE TWO', receipt)
        self.assertNotIn('fixture reply', receipt)
        self.assertNotIn('synthetic archive', receipt)

    def test_short_brackets_qualify_both_trials(self):
        result = self.score()
        self.assertTrue(result['passed'])
        for trial in ('B1', 'B2'):
            self.assertGreater(result['contrasts'][trial]['ci95'][0], 1)
            self.assertAlmostEqual(result['contrasts'][trial]['ratio'], 1.25)
            self.assertEqual(result['arms'][trial]['long']['verified'], 6)
            self.assertEqual(result['arms'][trial]['long']['drafts']['accepted'], 48)
        json.dumps(result, allow_nan=False)

    def test_long_loss_answer_changes_and_stock_draft_drift_are_descriptive(self):
        row = self.panels['B2']['long'][0]
        row.update(answer=p.digest('different reply'), primary=False, verified=False, code='format')
        stock = self.panels['A2']['cases'][0]
        stock['native']['draft_n_accepted'] -= 1
        result = self.score()
        self.assertFalse(result['passed'])
        self.assertFalse(result['stable'])
        self.assertEqual(result['contrasts']['B2']['long_lost'], [row['name']])
        self.assertTrue(result['contrasts']['B2']['short_passed'])
        self.assertEqual(result['arms']['B2']['answer_differences']['A1']['long'], [row['name']])
        self.assertEqual(result['arms']['A2']['draft_changes_from_a1'], [stock['name']])
        self.assertEqual(result['arms']['B2']['long']['verified'], 5)

    def test_secondary_regression_blocks_despite_both_short_speedups(self):
        for row in self.panels['B1']['long']:
            row['native']['predicted_ms'] = 1050.
            row['native']['predicted_per_second'] = row['out'] / 1.05
            row['ttft_s'] = row['visible_ttft_s'] = .6
        result = self.score()
        self.assertFalse(result['passed'])
        self.assertTrue(result['stable'])
        self.assertTrue(result['contrasts']['B1']['short_passed'])
        self.assertIn('long native decode regression', result['contrasts']['B1']['reasons'])
        self.assertIn('long median ttft_s regression', result['contrasts']['B1']['reasons'])

    def test_reject_incomplete_or_unbound_receipts(self):
        for corrupt, error in (
                (lambda arm: arm['long'][1].update(cached=219999), 'cache coverage'),
                (lambda arm: arm['long'][1]['native'].pop('draft_n_accepted'), 'draft coverage'),
                (lambda arm: arm['long'].reverse(), 'case identity'),
                (lambda arm: arm['long'][0].update(finish='length'), 'finish'),
                (lambda arm: arm['seed'].update(answer=p.digest('wrong seed')), 'seed answer'),
                (lambda arm: arm['tool'].update(request=p.digest('wrong tool')), 'case identity'),
                (lambda arm: arm['long'][0].update(decode_s=float('nan')), 'decode timing'),
                (lambda arm: arm.update(long_wall_s=1), 'panel wall')):
            with self.subTest(error=error):
                original = self.panels['B2']
                self.panels['B2'] = copy.deepcopy(original)
                corrupt(self.panels['B2'])
                with self.assertRaisesRegex(p.Invalid, error):
                    self.score()
                self.panels['B2'] = original

    def test_seed_deadline_stops_without_a_retry_or_continuation(self):
        f = PortablePanel()
        with self.assertRaisesRegex(p.Invalid, 'long request over deadline'):
            f.measure(overrun=True)
        self.assertEqual(len(f.requests), 25)
        self.assertEqual(len(f.emitted), 24)

    def test_late_worker_clips_requests_but_keeps_grading_reserve(self):
        f = PortablePanel()
        self.assertEqual(len(cta.rows(f.measure(long_work_s=80))), 31)
        f = PortablePanel()
        with self.assertRaisesRegex(p.Invalid, 'insufficient long request'):
            f.measure(long_work_s=56)
        self.assertEqual(len(f.requests), 24)
        f = PortablePanel()
        with self.assertRaisesRegex(p.Invalid, 'long request over deadline or grading reserve'):
            f.measure(long_work_s=62.5)
        self.assertEqual(len(f.requests), 26)
        self.assertEqual(len(f.emitted), 25)


if __name__ == '__main__':
    unittest.main()
