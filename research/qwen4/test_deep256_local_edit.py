import unittest
from types import SimpleNamespace

import deep256_local_edit as edit
from deep256_panel import digest, Invalid
from test_deep256_prefix_audit import row
from test_deep256_prefix_gate import arm
from test_deep256_prefix_repairs import render, response, task


def patch(old, new):
    return f'<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE'


class LocalEdit(unittest.TestCase):
    def test_exact_lines_including_boundaries(self):
        source = 'def f():\n    a = 1\n    return 0'
        self.assertEqual(edit.apply_edit(source, patch('    return 0', '    return a')),
                         'def f():\n    a = 1\n    return a')
        self.assertEqual(edit.apply_edit(source, patch('def f():\n    a = 1', 'def f():')),
                         'def f():\n    return 0')
        self.assertEqual(edit.apply_edit(source, patch('    a = 1', '')), 'def f():\n    return 0')

    def test_reject_ambiguous_malformed_or_unchanged(self):
        for reply in [patch('x', 'z'), patch('x\nx', 'z'), patch(' y', 'y'), patch('', 'z'),
                      patch('y', 'y'), patch('y', 'z') + '\n' + patch('y', 'q'), 'y', '```python\ny\n```']:
            with self.subTest(reply=reply):
                self.assertIsNone(edit.apply_edit('x\nx\nx\ny', reply))

    def test_failed_edit_cannot_bypass_format_or_leak_into_next_writer(self):
        expected = '```python\ndef one(): return 1\n```'
        for answer, ok in [(expected, False), (patch('def one(): return 0', 'def one(): return 1'), True)]:
            calls = []
            answers = iter(['bad private answer', answer, 'done'])

            def chat(body):
                calls.append(body['messages'][-1]['content'])
                return response(body, next(answers))

            def grade(t, text):
                correct = text == (expected if t.name == 'one' else 'done')
                return dict(ok=correct, reason='' if correct else 'wrong result')

            result = edit.workload.workload(chat, SimpleNamespace(measure=render), [task('one'), task('two')],
                                            grade, pin=True, repair=edit.repair)
            self.assertEqual(calls[0], task('one').prompt)
            self.assertIn('bad private answer', calls[1])
            self.assertIn('wrong result', calls[1])
            self.assertEqual(calls[2], task('two').prompt)
            self.assertEqual(result['summary']['solved'], 1 + ok)
            retry = result['rows'][0]['calls'][1]
            self.assertEqual(retry['answer'], digest(answer))
            self.assertEqual(retry['submission'], digest(expected if ok else ''))


class MatchedRates(unittest.TestCase):
    def setUp(self):
        self.names = dict(repairs=list(edit.audit.hidden.CASES), transfer=['rental', 'other'])
        self.arms = [arm(), arm(), arm()]
        for i, sample in enumerate(self.arms):
            candidate = i == 1
            for key, names in self.names.items():
                rows = [dict(row(name, 100), seconds=1 if candidate else 2) for name in names]
                first = rows[0]
                first['checks'] = [dict(ok=False, reason='wrong'), dict(ok=candidate, reason='' if candidate else 'wrong')]
                call = dict(first['calls'][0], role='retry', answer=digest('patch' if candidate else 'failed'))
                if candidate:
                    call.update(applied=True, submission=digest('fixed'))
                first['calls'].append(call)
                sample[key] = dict(rows=rows, signature=edit.workload._signature(rows),
                                   summary=dict(seconds=sum(r['seconds'] for r in rows)))
            sample['holdouts'] = {name: [dict(ok=True, answer=digest('answer'))] for name in self.names['repairs']}
            sample['holdouts'][self.names['repairs'][0]] = [dict(ok=False, answer=digest('answer')),
                                                            dict(ok=candidate, answer=digest('fixed' if candidate else 'failed'))]

    def test_gain_requires_matching_first_answers_and_cache(self):
        result = edit.decide(self.arms, self.names)
        self.assertTrue(result['passed'], result['reasons'])
        self.assertEqual(result['metrics']['transfer']['gained'], ['rental'])
        for field, value in [('answer', digest('other')), ('cached', 101)]:
            batch = self.arms[1]['transfer']
            batch['rows'][0]['calls'][0][field] = value
            batch['signature'] = edit.workload._signature(batch['rows'])
            result = edit.decide(self.arms, self.names)
            self.assertIn('transfer: unpaired writers', result['reasons'])
            self.assertIsNone(result['metrics']['transfer']['paired_ci95'])
            batch['rows'][0]['calls'][0][field] = self.arms[0]['transfer']['rows'][0]['calls'][0][field]

    def test_reconstructed_submission_must_pass_holdout(self):
        probe = self.arms[1]['holdouts'][self.names['repairs'][0]][1]
        probe['ok'] = False
        result = edit.decide(self.arms, self.names)
        self.assertIn('accepted answer failed holdout', result['reasons'])
        self.assertEqual(result['metrics']['repairs']['gained'], [])
        probe['answer'] = digest('patch')
        with self.assertRaises(Invalid):
            edit.decide(self.arms, self.names)

    def test_opt_out_and_control_drift_block_fast_candidate(self):
        self.arms[1]['samples'][7]['cached_tokens'] = 1
        panel = self.arms[2]['transfer']
        panel['rows'][0]['calls'][1]['answer'] = digest('unexpected')
        panel['signature'] = edit.workload._signature(panel['rows'])
        result = edit.decide(self.arms, self.names)
        self.assertIn('probe cache mismatch: prefix-opt-out', result['reasons'])
        self.assertIn('transfer: control signature drift', result['reasons'])
