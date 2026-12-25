import json
from types import SimpleNamespace
import unittest

import deep256_shared_writer as shared
from deep256_panel import Invalid, digest
from test_deep256_local_edit import patch
from test_deep256_prefix_repairs import render, response, task


class SharedWriter(unittest.TestCase):
    def setUp(self):
        self.tasks = [task('one'), task('two'), task('three')]
        self.names = [t.name for t in self.tasks]
        self.messages = []
        self.fixtures = SimpleNamespace(measure=render)
        self.failed = 'private failed submission'
        self.edit = patch('def one(): return 0', 'def one(): return 1')
        self.whole = 'unsolved rewrite'

    def chat(self, replies):
        responses = iter(replies)

        def send(body):
            self.messages.append(body)
            return response(body, next(responses), cached=100)
        return send

    @staticmethod
    def grade(t, text):
        ok = text == '```python\ndef one(): return 1\n```' if t.name == 'one' else text == 'ok'
        return dict(ok=ok, reason='' if ok else 'wrong result')

    def panel(self):
        chat = self.chat([self.failed, 'ok', 'ok', self.whole, self.edit, self.edit, self.whole])
        return shared._run(chat, self.fixtures, self.tasks, self.grade, {})

    def test_one_writer_and_exact_previous_policy_prompts(self):
        result = self.panel()
        messages, self.messages = self.messages, []
        self.assertEqual(len(messages), 7)
        self.assertEqual([m['messages'][-1]['content'] for m in messages[:3]], [t.prompt for t in self.tasks])
        for repair, answer, indices in [(shared.edit.prod.repair, self.whole, (3, 6)),
                                        (shared.edit.repair, self.edit, (4, 5))]:
            self.messages = []
            shared.workload.workload(self.chat([self.failed, answer, 'ok', 'ok']), self.fixtures,
                                     self.tasks, self.grade, pin=True, repair=repair)
            for i in indices:
                self.assertEqual(messages[i], self.messages[1])
        for text in (self.failed, self.whole, 'def one()', self.edit):
            self.assertNotIn(text, json.dumps(result))

    def test_each_policy_pays_for_one_writer_batch_and_its_own_sweep(self):
        panel = self.panel()
        for row in panel['writers']:
            row['seconds'] = 1.
        for sweep, seconds in zip(panel['sweeps'], [4, 1, 2, 5]):
            sweep['seconds'] = sweep['rows'][0]['seconds'] = seconds
        panel['summary'].update(writer_s=3., seconds=15.)
        result = shared.compare(panel, self.names, {})
        self.assertEqual(result['seconds'], [7, 4, 5, 8])
        self.assertEqual(result['solved'], [2, 3, 3, 2])
        for pair, expected in zip(result['comparisons'], (21/8, 21/10), strict=True):
            self.assertAlmostEqual(pair['ratio'], expected)
        self.assertEqual(result['comparisons'][0]['gained'], ['one'])

    def test_example_only_enters_target_retries_and_never_changes_the_parent(self):
        hint = 'Worked example: return the next integer.'
        examples = {'one': hint, 'three': 'unused example'}
        fixed = '```python\ndef one(): return 1\n```'
        chat = self.chat([self.failed, 'failed control', 'ok', self.whole, 'ok', fixed, 'ok',
                          fixed, 'ok', self.whole, 'ok'])
        panel = shared._run(chat, self.fixtures, self.tasks, self.grade, {}, examples=examples)
        prompts = [body['messages'][-1]['content'] for body in self.messages]
        self.assertEqual([i for i, prompt in enumerate(prompts) if hint in prompt], [5, 7])
        self.assertNotIn('unused example', str(self.messages))
        self.assertEqual(prompts[5].replace('\n' + hint, ''), prompts[3])
        self.assertEqual(len(set(prompts[4::2])), 1)
        result = shared.compare(panel, self.names, {}, examples=examples)
        self.assertEqual(result['solved'], [2, 3, 3, 2])
        self.assertEqual(result['comparisons'][0]['gained'], ['one'])
        for sweep in panel['sweeps'][1:3]:
            sweep['rows'][1]['call']['prompt'] = digest('contaminated control')
        with self.assertRaises(Invalid):
            shared.compare(panel, self.names, {}, examples=examples)

    def test_extra_holdout_can_veto_public_example_recovery(self):
        examples = {'one': 'Worked example: return one.'}
        fixed = '```python\ndef one(): return 1\n```'
        chat = self.chat([self.failed, 'ok', 'ok', self.whole, fixed, fixed, self.whole])
        panel = shared._run(chat, self.fixtures, self.tasks, self.grade, {}, examples=examples)
        panel['writers'][0]['hidden'] = False
        for sweep in panel['sweeps']:
            sweep['rows'][0]['hidden'] = False
        result = shared.compare(panel, self.names, {'one'}, examples=examples)
        self.assertIn('accepted answer failed holdout: one', result['reasons'])
        self.assertEqual(result['solved'], [2, 2, 2, 2])

    def test_bad_lineage_missing_repeat_and_changed_inputs_rejected(self):
        for damage in ('parent', 'prompt', 'missing', 'order', 'grade'):
            panel = self.panel()
            sweep = panel['sweeps'][2]
            row = sweep['rows'][0]
            if damage == 'parent':
                row['parent'] = digest('other writer')
            if damage == 'prompt':
                row['call']['prompt'] = digest('other retry')
            if damage == 'missing':
                sweep['rows'].clear()
            if damage == 'order':
                panel['sweeps'].reverse()
            if damage == 'grade':
                row['graded'] = row['call']['answer']
            with self.subTest(damage=damage), self.assertRaises(Invalid):
                shared.compare(panel, self.names, {})

    def test_repeated_output_or_cache_drift_and_hidden_failure_block(self):
        panel = self.panel()
        for row in panel['writers']:
            if row['name'] == 'one':
                row['hidden'] = False
        for sweep in panel['sweeps']:
            sweep['rows'][0]['hidden'] = False
        panel['sweeps'][1]['rows'][0]['call'].update(cached=101, answer=digest('other edit'))
        result = shared.compare(panel, self.names, {'one'})
        self.assertEqual(result['solved'], [2, 2, 2, 2])
        for reason in ('retry cache mismatch: one', 'edit signature drift', 'accepted answer failed holdout: one'):
            self.assertIn(reason, result['reasons'])
