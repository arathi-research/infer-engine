import copy
import json
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import deep256_campaign_effort as effort
import deep256_panel as p
from deep256_repairs import MISMATCH, Task
from deep256_retry import HINTS


class Fixtures:
    def measure(self, body):
        low = body.get('reasoning_effort') == 'low'
        render = p.digest([body['messages'], body.get('chat_template_kwargs'), low])
        return render, 12 if low else 11


class Experiment(unittest.TestCase):
    def setUp(self):
        patches = self.enterContext(ExitStack())
        self.fixtures = Fixtures()
        self.tasks = tuple(Task(name, 'Original function: '+name) for name in (*HINTS, *(f'transfer{i}' for i in range(6))))
        self.index = {task.prompt: i for i, task in enumerate(self.tasks)}
        self.failures = set(range(8, 14)) | {16, 17}
        self.gains = {8, 9, 10, 11, 16}
        self.clock = 0.
        self.low_cache = 0
        self.reasoning = None
        self.calls = []
        self.emitted = []
        self.graded = []
        patches.enter_context(patch.object(effort.c, 'tasks', return_value=self.tasks))
        patches.enter_context(patch.object(effort.c, 'checks', side_effect=lambda task: 2 if task == self.tasks[0] else 1))
        patches.enter_context(patch.object(effort.c, 'grade', side_effect=self.grade))
        patches.enter_context(patch.object(effort, 'now', side_effect=lambda: self.clock))
        self.spec = effort.prepare(None, 'effort', self.fixtures)

    def chat(self, body, *, check=None):
        if check:
            check()
        self.clock += .5
        text = body['messages'][0]['content']
        low = body.get('reasoning_effort') == 'low'
        retry = 'reasoning_budget_tokens' in body
        tool = bool(body.get('tools'))
        model = 'qwen4-strata-256k'
        mode = 'low' if low else 'off' if retry else 'writer'
        index = self.index.get(text.split('\n')[0])
        if retry:
            self.assertEqual(len([r for r in self.emitted if r.get('event') == 'failure_roster']), 1)
            self.assertEqual(body['max_tokens'], 768)
            self.assertEqual(body['reasoning_budget_tokens'], 128)
            self.assertIs(body['cache_prompt'], False)
            self.assertIs(body['strata_checkpoint'], False)
            if low:
                self.assertNotIn('chat_template_kwargs', body)
            else:
                self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': False})
        self.calls.append((mode, index, text))
        content = '' if tool else 'OK' if index is None else f'{mode}:{index}:PRIVATE_SUBMISSION'
        reasoning = 'PRIVATE_THOUGHT' if low else ''
        n = self.fixtures.measure(body)[1]
        cached = self.low_cache if low else 0
        out = 4
        usage = dict(prompt_tokens=n, completion_tokens=out, total_tokens=n+out,
                     completion_tokens_details={'reasoning_tokens': 2 if low else 0})
        if low and self.reasoning == 'missing':
            del usage['completion_tokens_details']
        if low and self.reasoning == 'ineffective':
            usage['completion_tokens_details']['reasoning_tokens'] = 0
            reasoning = ''
        if low and self.reasoning == 'unaccounted':
            usage['completion_tokens_details']['reasoning_tokens'] = 0
        if low and self.reasoning == 'bool':
            usage['completion_tokens_details']['reasoning_tokens'] = True
        if not low and retry and self.reasoning == 'off-leak':
            usage['completion_tokens_details']['reasoning_tokens'] = 2
            reasoning = 'PRIVATE_THOUGHT'
        return dict(model=model, content=content, reasoning=reasoning, tool_name='read_file' if tool else '',
                    tool_args='{"path":"policy.txt"}' if tool else '', call_id='private-id' if tool else '',
                    finish='tool_calls' if tool else 'stop', usage=usage, timings=dict(prompt_n=n-cached, cache_n=cached,
                    predicted_n=out, prompt_ms=20, predicted_ms=300), prompt_tokens=n, completion_tokens=out,
                    cached_tokens=cached, ttft_s=.1, visible_ttft_s=None if tool else .2 if low else .1, wall_s=.5)

    def grade(self, task, content):
        self.clock += .25
        mode, i, _ = content.split(':')
        i = int(i)
        self.graded.append((mode, i))
        ok = i not in self.failures or (mode == 'low' and i in self.gains)
        holdout = False if i == 0 else None
        reason = '' if ok else 'PRIVATE_TRANSFER_DIAGNOSTIC' if i >= 16 else MISMATCH
        return dict(ok=ok, reason=reason, holdout=holdout, verified=ok and holdout is not False,
                    code='holdout' if holdout is False else 'pass' if ok else 'mismatch')

    def arm(self, worker, *, budget=lambda: 240):
        self.calls = []
        self.emitted = []
        self.graded = []
        return effort._measure(self.chat, budget, self.emitted.append, None, None,
                               fixtures=self.fixtures, worker=worker, spec=self.spec)

    def pair(self):
        return [self.arm(label) for label in effort.WORKERS]

    def test_paired_workers_pay_writer_and_tool_once_and_keep_only_primary_feedback(self):
        arms = self.pair()
        result = effort.decide(arms, spec=self.spec)
        self.assertFalse(result['speed'])
        self.assertTrue(result['quality'], result['reasons'])
        for worker in result['workers']:
            ordered = list(worker['reports'].values())
            self.assertEqual([x['wall_s'] for x in ordered], [23.] * 3)
            self.assertEqual([x['tool_s'] for x in ordered], [.5] * 3)
            self.assertEqual([x['native']['predicted_n'] for x in ordered], [4*(22+8+1)] * 3)
            self.assertGreater(worker['ci95'][0], 1)
            self.assertNotIn(self.tasks[0].name, worker['first_pass']['original'])
            self.assertIn(self.tasks[16].name, worker['gained'])
            self.assertEqual(worker['reports']['B']['retry_latency']['visible_ttft_s']['median'], .2)
            self.assertEqual(worker['reports']['A1']['retry_latency']['visible_ttft_s']['median'], .1)
        second = arms[1]
        self.assertEqual([f['name'] for f in second['roster']['failures']],
                         [self.tasks[i].name for i in sorted(self.failures)])
        self.assertEqual([(mode, i) for mode, i, _ in self.calls if mode != 'writer'],
                         [(mode, i) for mode in ('off', 'low', 'off') for i in sorted(self.failures)])
        for mode, index, text in self.calls:
            if mode != 'writer' and index >= 16:
                self.assertEqual(text, self.tasks[index].prompt+'\n\n'+effort.TRANSFER_FEEDBACK)
            elif mode != 'writer':
                self.assertIn(HINTS[self.tasks[index].name], text)
            self.assertNotIn('PRIVATE_', text)
        self.assertTrue(all('PRIVATE_' not in json.dumps(r) for r in (*arms, *self.emitted)))

    def test_rate_win_requires_visible_latency_and_throughput(self):
        arms = self.pair()
        for arm in arms:
            for row in arm['sweeps'][1]['cases']:
                row['out'] = row['native']['predicted_n'] = 6
        slow = effort.decide(arms, spec=self.spec)
        self.assertTrue(slow['quality'] and not slow['speed'])
        self.assertTrue(all(not w['latency_ok'] and w['throughput_ok'] for w in slow['workers']))
        for arm in arms:
            for row in arm['sweeps'][1]['cases']:
                row['visible_ttft_s'] = .1
        self.assertTrue(effort.decide(arms, spec=self.spec)['speed'])
        for arm in arms:
            for row in arm['sweeps'][1]['cases']:
                row['out'] = row['native']['predicted_n'] = 5
        slow = effort.decide(arms, spec=self.spec)
        self.assertTrue(slow['quality'] and not slow['speed'])
        self.assertTrue(all(w['latency_ok'] and not w['throughput_ok'] for w in slow['workers']))

    def test_empty_unsupported_and_ineffective_dispositions(self):
        for mode, disposition in [('missing', 'unsupported'), ('ineffective', 'ineffective'), (None, 'empty')]:
            with self.subTest(disposition=disposition):
                self.reasoning = mode
                if mode is None:
                    self.failures.clear()
                arms = self.pair()
                result = effort.decide(arms)
                self.assertEqual(result['disposition'], 'blocked')
                self.assertEqual(result['reasons'], [disposition])
                self.assertEqual([a['status'] for a in arms], [disposition]*2)
                self.assertEqual([len(a['sweeps']) for a in arms], [2 if mode else 0]*2)
                self.assertEqual([r['event'] for r in self.emitted if 'event' in r].count('failure_roster'), 1)

    def test_reasoning_malformed_or_leaked_never_enters_a_policy_view(self):
        for case in ('unaccounted', 'off-leak', 'bool'):
            with self.subTest(case=case):
                self.reasoning = case
                with self.assertRaises(p.Invalid):
                    self.arm(effort.WORKERS[0])
                self.assertFalse(any(r.get('event') == 'retry' and r['policy'] == 'B' for r in self.emitted))
                self.assertEqual(self.emitted[-1]['event'], 'invalid_output')
                self.assertNotIn('PRIVATE_', json.dumps(self.emitted[-1]))
                self.assertEqual(sum(r.get('event') == 'failure_roster' for r in self.emitted), 1)

    def test_truncated_second_control_is_recorded_but_not_graded_or_retried(self):
        chat = self.chat

        def truncate(body, *, check=None):
            response = chat(body, check=check)
            if self.calls[-1][:2] == ('off', 8) and self.calls.count(self.calls[-1]) == 2:
                response.update(finish='length', completion_tokens=768)
                response['timings']['predicted_n'] = response['usage']['completion_tokens'] = 768
                response['usage']['total_tokens'] = response['prompt_tokens'] + 768
            return response

        with patch.object(self, 'chat', truncate), self.assertRaisesRegex(p.Invalid, 'nonterminal'):
            self.arm(effort.WORKERS[0])
        self.assertEqual(self.emitted[-1], dict(event='invalid_output', policy='A2', name=self.tasks[8].name,
                                                finish='length', prompt_tokens=11, completion_tokens=768,
                                                cached_tokens=0))
        self.assertEqual(self.calls[-1][:2], ('off', 8))
        self.assertEqual(self.calls.count(self.calls[-1]), 2)
        self.assertEqual(self.graded.count(('off', 8)), 1)

    def test_valid_but_unequal_native_reuse_blocks_attribution(self):
        self.low_cache = 1
        report = effort.decide(self.pair())
        self.assertFalse(report['passed'])
        self.assertIn('retry-cache-drift', report['reasons'])

    def test_bad_lineage_reordered_rows_and_changed_visible_message_fail_closed(self):
        arms = self.pair()
        for field, value, reason in [('parent', 'some other writer', 'retry lineage'),
                                     ('visible', 'different visible prompt', 'visible retry text')]:
            with self.subTest(field=field):
                edited = copy.deepcopy(arms)
                edited[0]['sweeps'][1]['cases'][0][field] = value
                with self.assertRaisesRegex(p.Invalid, reason):
                    effort.decide(edited)
        edited = copy.deepcopy(arms)
        edited[0]['sweeps'][1]['cases'].reverse()
        with self.assertRaisesRegex(p.Invalid, 'retry lineage or order'):
            effort.decide(edited)
        edited = copy.deepcopy(arms)
        edited[1]['roster']['failures'][0]['parent'] = 'another answer'
        with self.assertRaisesRegex(p.Invalid, 'sealed failure roster'):
            effort.decide(edited)
        with self.assertRaisesRegex(p.Invalid, 'reordered effort worker'):
            effort.decide(arms[::-1])

    def test_control_answer_drift_is_not_a_qualified_gain(self):
        arms = self.pair()
        arms[1]['sweeps'][2]['cases'][0]['answer'] = p.digest('different valid-looking answer')
        result = effort.decide(arms)
        self.assertFalse(result['passed'])
        self.assertIn('off-control-drift', result['reasons'])

    def test_lost_independent_verdict_cannot_create_a_solve(self):
        arms = self.pair()
        arms[0]['writers'][0].update(holdout=None, verified=True, code='pass')
        with self.assertRaisesRegex(p.Invalid, 'writer holdout'):
            effort.decide(arms, spec=self.spec)

    def test_equal_counts_with_different_gain_identities_do_not_promote(self):
        left = self.arm(effort.WORKERS[0])
        self.gains = self.gains - {16} | {17}
        right = self.arm(effort.WORKERS[1])
        report = effort.decide([left, right])
        self.assertFalse(report['passed'])
        self.assertIn('different-gain-identities', report['reasons'])

    def test_expired_reserve_during_writer_cannot_start_checker(self):
        admitted = iter((240, 240, 120))
        with self.assertRaisesRegex(p.Invalid, 'send exhausted checker reserve'):
            self.arm(effort.WORKERS[0], budget=lambda: next(admitted))
        self.assertFalse(self.graded)
        self.assertFalse(any(r.get('event') == 'failure_roster' for r in self.emitted))

    def test_late_independent_check_reserve_does_not_grade_or_seal(self):
        def budget():
            return 120 if any(index == 0 for _, index, _ in self.calls) else 240

        with self.assertRaisesRegex(p.Invalid, 'late effort checker admission'):
            self.arm(effort.WORKERS[0], budget=budget)
        self.assertFalse(self.graded)
        self.assertFalse(any(r.get('event') == 'failure_roster' for r in self.emitted))
