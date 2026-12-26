"""CPU-only Nano response and admission edges. No network or generated-code execution."""
import copy
import json
import re
import unittest

import deep256_nano_panel as nano


def tool_message(args='{"path":"policy.txt"}'):
    call = dict(type='function', id='private-call-id', function=dict(name='read_file', arguments=args))
    return dict(role='assistant', content=None, tool_calls=[call])


class Tool(unittest.TestCase):
    def test_no_ambiguous_grants(self):
        duplicate = tool_message()
        duplicate['tool_calls'] *= 2
        for message in (duplicate, tool_message('{"path":"other","path":"policy.txt"}'),
                        tool_message('{"path":"policy.txt","extra":false}'),
                        tool_message('{"path":"../policy.txt"}'), tool_message({'path': 'policy.txt'}),
                        dict(tool_message(), content='also do this')):
            self.assertFalse(nano._tool_ok(message, 'tool_calls'))
        self.assertFalse(nano._tool_ok(tool_message(), 'length'))


class Grading(unittest.TestCase):
    expected = 'first-tag\nsecond-tag'

    def response(self, prompt=260000, completion=5):
        return dict(model='qwen', choices=[dict(
            message=dict(role='assistant', content=self.expected), finish_reason='stop')],
            usage=dict(prompt_tokens=prompt, completion_tokens=completion,
                       total_tokens=prompt + completion),
            timings=dict(cache_n=0, prompt_n=prompt, predicted_n=completion))

    def grade(self, response, **options):
        row = dict(kind='recall', max_tokens=128, ok=False)
        nano._grade(row, response, None, self.expected, model='qwen',
                    context=262144, min_recall=260000, **options)
        return row

    def test_deep_recall_exact_limits(self):
        for prompt in (260000, 262144 - 128):
            with self.subTest(prompt=prompt):
                self.assertTrue(self.grade(self.response(prompt))['ok'])
        for prompt in (259999, 262144 - 128 + 1):
            with self.subTest(prompt=prompt), self.assertRaises(nano.deep.Invalid):
                self.grade(self.response(prompt))

    def test_deep_recall_requires_native_uncached_consistent_counts(self):
        base = self.response()
        variants = []
        response = copy.deepcopy(base)
        del response['timings']
        variants.append(response)
        for key in ('cache_n', 'prompt_n', 'predicted_n'):
            response = copy.deepcopy(base)
            del response['timings'][key]
            variants.append(response)
        for key, value in (('cache_n', True), ('cache_n', 1),
                           ('prompt_n', 259999), ('predicted_n', 4)):
            response = copy.deepcopy(base)
            response['timings'][key] = value
            variants.append(response)
        response = copy.deepcopy(base)
        response['timings'].update(cache_n=1, prompt_n=259999)
        variants.append(response)
        response = copy.deepcopy(base)
        response['usage']['prompt_tokens_details'] = {'cached_tokens': 1}
        variants.append(response)
        response = copy.deepcopy(base)
        response['usage']['total_tokens'] += 1
        variants.append(response)
        for response in variants:
            with self.subTest(response=response), self.assertRaises(nano.deep.Invalid):
                self.grade(response)

    def test_deep_recall_requires_exact_response_and_context(self):
        for answer in ('second-tag\nfirst-tag', self.expected + '\nextra-tag',
                       ' ' + self.expected, self.expected + '\n'):
            response = self.response()
            response['choices'][0]['message']['content'] = answer
            with self.subTest(answer=answer), self.assertRaises(nano.deep.Invalid):
                self.grade(response)
        with self.assertRaises(nano.deep.Invalid):
            nano._grade(dict(kind='recall', max_tokens=128, ok=False), self.response(),
                        None, self.expected, model='qwen', context=131072, min_recall=260000)

    def test_legacy_recall_bounds_and_whitespace(self):
        for prompt, accepted in ((127999, False), (128000, True),
                                 (131072 - 128, True), (131072 - 128 + 1, False)):
            response = self.response(prompt)
            response['model'] = nano.MODEL
            response['choices'][0]['message']['content'] = ' ' + self.expected + '\n'
            row = dict(kind='recall', max_tokens=128, ok=False)
            with self.subTest(prompt=prompt):
                if accepted:
                    nano._grade(row, response, None, self.expected)
                    self.assertTrue(row['ok'])
                else:
                    with self.assertRaises(nano.deep.Invalid):
                        nano._grade(row, response, None, self.expected)

    def test_expanded_flag_reaches_repair_grader(self):
        response = self.response(80)
        response['choices'][0]['message']['content'] = 'not a fenced completion'
        row = dict(kind='repair', max_tokens=128, ok=False)
        task = nano.repairs.tasks(expanded=True)[8]
        with self.assertRaisesRegex(nano.deep.Invalid, '^Return just one python fenced code block\\.$'):
            nano._grade(row, response, task, None, model='qwen', context=262144, expanded=True)
        self.assertFalse(row['ok'])


class Panel(unittest.TestCase):
    def setUp(self):
        self.remaining = 900
        self.after_count = 900
        self.recall_usage = None
        self.recall_finish = 'stop'
        self.needle = None
        self.recall_sent = False

    def post(self, path, body, timeout):
        if path == '/tokenize':
            count = len(body['content']) // 6
            if body['add_special']:
                self.templated = count
                self.remaining = self.after_count
            return {'tokens': [7] * count}
        text = body['messages'][0]['content']
        if path == '/apply-template':
            self.needle = re.search(r'\b[0-9a-f]{16}\b', text)[0]
            return {'prompt': '<user>' + text + '</user><assistant>'}
        prompt, finish = 80, 'stop'
        if 'tools' in body:
            message, finish = tool_message(), 'tool_calls'
        elif self.needle:
            self.recall_sent = True
            message = dict(role='assistant', content=self.needle)
            prompt, finish = self.recall_usage or self.templated, self.recall_finish
        else:
            # Unfenced answers are rejected by the actual grader before entering the sandbox.
            text = 'private-answer' if body['max_tokens'] == 768 else 'OK'
            message = dict(role='assistant', content=text, reasoning_content='private-reasoning')
        return dict(model='nano61', choices=[dict(message=message, finish_reason=finish)],
                    timings=dict(prompt_per_second=100.25, predicted_per_second=17, trace='private-trace'),
                    usage=dict(prompt_tokens=prompt, completion_tokens=5, total_tokens=prompt+5,
                               diagnostics='private-debug'))

    def panel(self):
        return nano.run(self.post, lambda: self.remaining)

    def test_failed_repairs_preserve_later_evidence_without_echoes(self):
        report = self.panel()
        self.assertTrue(report['complete'])
        self.assertFalse(report['ok'])
        self.assertEqual(report['repairs_passed'], 0)
        repair_rows = [row for row in report['cases'] if row['kind'] == 'repair']
        self.assertEqual(len(repair_rows), 8)
        self.assertTrue(all(not row['ok'] and row['reason'] for row in repair_rows))
        tool, recall = report['cases'][-2:]
        self.assertTrue(tool['ok'] and recall['ok'])
        self.assertGreaterEqual(recall['usage']['prompt_tokens'], 128000)
        self.assertLessEqual(recall['usage']['prompt_tokens'] + recall['max_tokens'], 131072)
        self.assertEqual(recall['timings'], dict(prompt_per_second=100.25, predicted_per_second=17))
        receipt = json.dumps(report, allow_nan=False)
        self.assertNotIn('private-', receipt)
        self.assertNotIn(self.needle, receipt)

    def test_recall_transport_failure_preserves_sanitized_grades(self):
        receipts = []

        def post(path, body, timeout):
            if path == nano.CHAT and self.needle:
                raise TimeoutError('recall timed out')
            return self.post(path, body, timeout)

        with self.assertRaisesRegex(TimeoutError, 'recall timed out'):
            nano.run(post, lambda: self.remaining,
                     on_case=lambda row: receipts.append(json.dumps(row, allow_nan=False)))

        rows = [json.loads(line) for line in receipts]
        self.assertEqual([row['name'] for row in rows],
                         ['warmup', *(task.name for task in nano.repairs.tasks()), 'tool'])
        self.assertTrue(all(not row['ok'] and row['reason'] for row in rows[1:-1]))
        self.assertTrue(rows[-1]['ok'])
        for line in receipts:
            self.assertNotIn('private-', line)
            self.assertNotIn(self.needle, line)

    def test_exact_needle_cannot_hide_short_prompt_or_truncation(self):
        for self.recall_usage, self.recall_finish in ((127999, 'stop'), (131072, 'stop'), (128000, 'length')):
            report = self.panel()
            self.assertFalse(report['cases'][-1]['ok'])
            self.needle = None

    def test_budget_falls_during_sizing(self):
        self.after_count = 10
        report = self.panel()
        self.assertFalse(self.recall_sent)
        self.assertFalse(report['complete'])
        self.assertFalse(report['ok'])
        self.assertEqual(report['stop'], 'insufficient time')
        self.assertTrue(report['cases'][-1]['ok'])

    def test_ownership_loss_is_not_a_model_failure(self):
        def guard():
            raise nano.deep.Invalid('ownership lost')

        with self.assertRaisesRegex(nano.deep.Invalid, 'ownership lost'):
            nano.run(self.post, guard)
