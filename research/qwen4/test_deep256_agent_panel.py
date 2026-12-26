"""CPU-only matched-panel edges. Unfenced repair replies never enter the sandbox."""
import json
import re
import threading
import unittest
from unittest.mock import patch

import deep256_agent_panel as panel

TAG = '24d0f9709ca8451a'


def reply(body, *, model='nano61', prompt=128000, recalled=None):
    finish = 'stop'
    message = dict(role='assistant', reasoning_content='private-reasoning')
    if 'tools' in body:
        finish = 'tool_calls'
        message['tool_calls'] = [dict(type='function', id='private-call', function=dict(
            name='read_file', arguments='{"path":"policy.txt"}'))]
    elif body['max_tokens'] == 128:
        text = body['messages'][0]['content']
        message['content'] = recalled or re.search(r'\b[0-9a-f]{16}\b', text)[0]
    else:
        message['content'] = 'OK' if body['max_tokens'] == 32 else 'private-not-a-patch'
    n = prompt if body['max_tokens'] == 128 else 64
    return dict(model=model, choices=[dict(message=message, finish_reason=finish)],
                usage=dict(prompt_tokens=n, completion_tokens=5, total_tokens=n+5),
                timings=dict(cache_n=0, prompt_n=n, predicted_n=5, debug='private-trace'))


class MatchedPanel(unittest.TestCase):
    def test_matched_requests_but_not_interchangeable_servers(self):
        control = panel.run(reply, lambda: 900, 'match', 'C1', TAG)
        qwen = panel.run(lambda body: reply(body, model='qwen4-strata-256k'), lambda: 900, 'match', 'qwen', TAG)
        for report in (control, qwen):
            self.assertTrue(report['complete'])
            self.assertFalse(report['ok'])
            self.assertEqual(report['repairs_passed'], 0)
            self.assertTrue(all(r['ok'] for r in report['cases'] if r['kind'] != 'repair'))
            warm, first, *_, tool, recall = report['cases']
            self.assertGreaterEqual(report['repair_tool_s'], tool['end_s'] + tool['grade_s'] - first['start_s'])
            self.assertLessEqual(report['repair_tool_s'], recall['start_s'] - warm['end_s'])
            receipt = json.dumps(report, allow_nan=False)
            self.assertNotIn(TAG, receipt)
            self.assertNotIn('private-', receipt)
        self.assertEqual([(r['name'], r['request_sha256']) for r in control['cases']],
                         [(r['name'], r['request_sha256']) for r in qwen['cases']])
        wrong = panel.run(reply, lambda: 900, 'match', 'qwen', TAG)
        self.assertTrue(all(not r['ok'] and r['reason'] == 'wrong model' for r in wrong['cases']))

    def test_dual_pairs_overlap_but_cross_slot_recall_fails(self):
        together = threading.Barrier(2, timeout=3)
        emitted = []

        def chat(body):
            if body['max_tokens'] in (768, 128):
                together.wait()
            # Both slots return the first archive's answer, simulating a crossed response.
            return reply(body, recalled=TAG)

        def record(row):
            self.assertIs(threading.current_thread(), threading.main_thread())
            emitted.append(row)

        report = panel.run(chat, lambda: 900, 'agents8', 'dual', TAG, on_case=record)
        self.assertTrue(report['complete'])
        self.assertEqual(emitted, report['cases'])
        paired = [r for r in emitted if r['kind'] in ('repair', 'recall')]
        for a, b in zip(paired[::2], paired[1::2], strict=True):
            self.assertLess(max(a['start_s'], b['start_s']), min(a['end_s'], b['end_s']))
        first, second = paired[-2:]
        self.assertTrue(first['ok'])
        self.assertFalse(second['ok'])
        self.assertEqual(second['reason'], 'answer mismatch')
        self.assertNotEqual(first['request_sha256'], second['request_sha256'])
        self.assertNotIn(TAG, json.dumps(emitted))

    def test_correct_recall_does_not_override_native_slot_bounds(self):
        for n in (127999, 131072 - 128 + 1):
            report = panel.run(lambda body: reply(body, prompt=n), lambda: 900, 'match', 'C2', TAG)
            self.assertFalse(report['cases'][-1]['ok'])
            self.assertEqual(report['cases'][-1]['usage']['prompt_tokens'], n)

    def test_exhausted_pair_preserves_receipts_without_claiming_a_rate(self):
        depleted = threading.Event()

        def chat(body):
            if body['max_tokens'] == 768:
                depleted.set()
            return reply(body)

        report = panel.run(chat, lambda: 30 if depleted.is_set() else 900, 'agents', 'dual', TAG)
        self.assertFalse(report['complete'])
        self.assertIsNone(report['verified_per_hour'])
        self.assertEqual([r.get('reason') for r in report['cases']],
                         [None, 'insufficient grading time', 'insufficient grading time'])

    def test_failed_transport_never_becomes_a_wrong_answer(self):
        emitted = []

        def chat(body):
            if body['max_tokens'] == 128:
                raise TimeoutError('lost connection')
            return reply(body)

        with self.assertRaisesRegex(TimeoutError, 'lost connection'):
            panel.run(chat, lambda: 900, 'agents', 'dual', TAG, on_case=emitted.append)
        self.assertTrue(emitted[-1]['ok'] and emitted[-1]['kind'] == 'tool')
        self.assertNotIn('private-', json.dumps(emitted))

    def test_controls_and_isolated_arms_end_after_tool(self):
        def chat(body):
            if body['max_tokens'] == 128 or threading.current_thread() is not threading.main_thread():
                self.fail('unexpected long or concurrent request')
            return reply(body)

        for mode, label in (('agents', 'C1'), ('agents8', 'C2'), ('tune', 'cache'), ('ngram', 'ngram')):
            report = panel.run(chat, lambda: 900, mode, label, TAG)
            self.assertTrue(report['complete'] and report['cases'][-1]['ok'])
            self.assertEqual(report['cases'][-1]['kind'], 'tool')

    def test_stack_arms_keep_the_standard_cold_panel(self):
        requests = []

        def chat(body):
            self.assertFalse(body['cache_prompt'])
            self.assertIs(threading.current_thread(), threading.main_thread())
            return reply(body)

        for mode in ('stack', 'stack11'):
            for label in panel.profiles.arms(mode):
                with self.subTest(mode=mode, label=label):
                    report = panel.run(chat, lambda: 900, mode, label, TAG)
                    self.assertTrue(report['complete'])
                    self.assertEqual(report['context'], 262144)
                    self.assertEqual([(r['kind'], r['max_tokens']) for r in report['cases']],
                                     [('warmup', 32)] + [('repair', 768)] * 8 + [('tool', 192)])
                    self.assertTrue(report['cases'][-1]['ok'])
                    self.assertNotIn('assisted_s', report)
                    requests.append([r['request_sha256'] for r in report['cases']])
        self.assertTrue(all(arm == requests[0] for arm in requests[1:]))

    def test_reach_arms_get_identical_cold_requests(self):
        _, expected = panel.archive(TAG)
        requests = []
        for mode in ('reach', 'plainreach'):
            for label in panel.profiles.arms(mode):
                with self.subTest(mode=mode, label=label):
                    model = 'qwen4-strata-256k' if label in ('Q1', 'Q2') else 'nano61'

                    def chat(body):
                        self.assertFalse(body['cache_prompt'])
                        self.assertIs(threading.current_thread(), threading.main_thread())
                        return reply(body, model=model, prompt=260000, recalled=expected)

                    report = panel.run(chat, lambda: 900, mode, label, TAG)
                    self.assertEqual(report['model'], model)
                    self.assertEqual(report['context'], 262144)
                    self.assertEqual([(r['kind'], r['max_tokens']) for r in report['cases']],
                                     [('warmup', 32)] + [('repair', 768)] * 8 + [('tool', 192), ('recall', 128)])
                    self.assertTrue(report['complete'] and report['cases'][-1]['ok'])
                    requests.append([r['request_sha256'] for r in report['cases']])
                    receipt = json.dumps(report, allow_nan=False)
                    for private in [TAG, 'private-', *expected.split()]:
                        self.assertNotIn(private, receipt)
        self.assertTrue(all(arm == requests[0] for arm in requests[1:]))

    def test_reach_reserves_recall_time_after_tool(self):
        budget = 900

        def chat(body):
            nonlocal budget
            self.assertNotEqual(body['max_tokens'], 128)
            if 'tools' in body:
                budget = 122
            return reply(body)

        report = panel.run(chat, lambda: budget, 'plainreach', 'C1', TAG)
        self.assertFalse(report['complete'])
        self.assertEqual(report['stop'], 'insufficient time')
        self.assertEqual(report['cases'][-1]['kind'], 'tool')
        self.assertEqual(report['verified_per_hour'], 0)

    def test_expanded_retries_only_failures_once_after_tool(self):
        tasks = panel.repairs.tasks(expanded=True)
        targeted, incomplete, still_fails = tasks[0], tasks[2], tasks[8]
        failed = (targeted, incomplete, still_fails)
        requests = []
        emitted = []

        def chat(body):
            prompt = body['messages'][0]['content']
            if body['max_tokens'] != 768:
                requests.append('tool' if 'tools' in body else 'warmup')
                return reply(body, model='qwen4-strata-256k')
            self.assertFalse(body['cache_prompt'])
            task = next(t for t in tasks if prompt.startswith(t.prompt))
            first = prompt == task.prompt
            requests.append(('first' if first else 'retry', task.name))
            if not first:
                self.assertNotIn('private-', prompt)
            result = reply(body, model='qwen4-strata-256k')
            choice = result['choices'][0]
            passes_grading = task != still_fails and (not first or task != targeted)
            choice['message']['content'] = 'private-pass' if passes_grading else 'private-fail'
            if first and task == incomplete:
                choice['finish_reason'] = 'length'
            return result

        def grade(_task, content, **_):
            ok = content == 'private-pass'
            return dict(ok=ok, reason='' if ok else panel.repairs.MISMATCH)

        with patch.object(panel.repairs, 'grade', side_effect=grade):
            report = panel.run(chat, lambda: 900, 'expanded', 'Q2', TAG, on_case=emitted.append)
        first = [('first', t.name) for t in tasks]
        retried = [('retry', t.name) for t in failed]
        self.assertEqual(requests, ['warmup', *first, 'tool', *retried])
        self.assertTrue(report['complete'])
        self.assertEqual(emitted, report['cases'])
        warm, *first_rows, tool = emitted[:len(tasks) + 2]
        retry_rows = emitted[len(tasks) + 2:]
        self.assertEqual([(r['kind'], r['name'], r['finish'], r['ok']) for r in first_rows],
                         [('repair', t.name, 'length' if t == incomplete else 'stop', t not in failed)
                          for t in tasks])
        self.assertTrue(tool['ok'])
        self.assertEqual([(r['kind'], r['name'], r['max_tokens'], r['ok']) for r in retry_rows],
                         [('retry', t.name, 768, t != still_fails) for t in failed])

        first_s, assisted_s = report['repair_tool_s'], report['assisted_s']
        tolerance = 1e-6
        first_start = first_rows[0]['start_s']
        retry_start = retry_rows[0]['start_s']
        retry_end = retry_rows[-1]['end_s'] + retry_rows[-1]['grade_s']
        self.assertGreaterEqual(first_s + tolerance, tool['end_s'] + tool['grade_s'] - first_start)
        self.assertLessEqual(first_s, retry_start - warm['end_s'] + tolerance)
        self.assertGreater(assisted_s, first_s)
        self.assertGreaterEqual(assisted_s - first_s + tolerance, retry_end - retry_start)
        self.assertLessEqual(assisted_s, report['wall_s'] - warm['end_s'] + tolerance)
        self.assertEqual(report['repairs_passed'], 13)
        self.assertEqual(report['verified_per_hour'], 3600 * 13 / first_s)
        self.assertEqual(report['assisted_passed'], 15)
        self.assertEqual(report['assisted_per_hour'], 3600 * 15 / assisted_s)
        self.assertNotIn('private-', json.dumps(report, allow_nan=False))

    def test_expanded_out_of_time_after_tool_keeps_only_first_pass_rate(self):
        budget = 900

        def chat(body):
            nonlocal budget
            if 'tools' in body:
                budget = 62
            return reply(body)

        report = panel.run(chat, lambda: budget, 'expanded', 'plus11', TAG)
        self.assertFalse(report['complete'])
        self.assertEqual(report['stop'], 'insufficient time')
        self.assertEqual(report['cases'][-1]['kind'], 'tool')
        self.assertEqual(report['verified_per_hour'], 0)
        self.assertIsNone(report['assisted_s'])
        self.assertIsNone(report['assisted_per_hour'])
