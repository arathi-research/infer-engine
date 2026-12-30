"""Portable repair-panel oracle tests, with no worker or grader processes."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import native_coding
import native_repair_inputs as repairs
import native_repair_oracle as oracle


_ORDER = ('A1', 'B1', 'B2', 'A2')
_MARKER = 'abcdef123456'
_EOT = 248046
_IMAGE, _RETAINED = 1024, 2048


class Tokenizer:
    def decode(self, ids):
        return ''.join({10: 'The sum is 42', 11: 'alternate'}.get(i, f'reply-{i}') for i in ids)


def bundle(rows):
    return {'output': ''.join(json.dumps(row) + '\n' for row in rows).encode()}


class RepairOracle(unittest.TestCase):
    def setUp(self):
        self.reference = object.__new__(native_coding.Reference)
        self.reference._tokenizer = Tokenizer()
        self.diagnostic = dict(
            marker=_MARKER,
            requests={arm: [dict(op=('reset' if i == 6 else
                                     'split' if arm == 'A' else
                                     'save' if i in (0, 7) else 'reuse'),
                                 cut=0 if i == 6 else 8) for i in range(13)] for arm in ('A', 'B')},
            specs={arm: dict(requests=[dict(prompt_ids=[100] * 16, max_tokens=24 if i == 6 else 512)
                                       for i in range(13)]) for arm in _ORDER})
        frozen = deepcopy(self.diagnostic)

        def check_plan(diag, reference):
            if diag != frozen or reference is not self.reference:
                raise ValueError('repair plan drift')

        plan = patch.object(repairs, 'check_plan', side_effect=check_plan)
        plan.start()
        self.addCleanup(plan.stop)
        grader = patch.object(native_coding, '_grade_submission',
                              return_value=({}, dict(checks=2, primary=True, holdout=True, verified=True)))
        self.grader = grader.start()
        self.addCleanup(grader.stop)
        self.rows = {arm: self.make_rows(arm) for arm in _ORDER}

    def make_rows(self, arm):
        rows = []
        for i in range(13):
            ids = [10 if i == 6 else 30 + i]
            capture = arm[0] == 'B' and i in (0, 7)
            hit = arm[0] == 'B' and i not in (0, 6, 7)
            meta = dict(op=self.diagnostic['requests'][arm[0]][i]['op'], committed=17, pending=None,
                        reused=8 if hit else 0, captured_bytes=_IMAGE if capture else 0,
                        restored_bytes=2 * _IMAGE if hit else 0,
                        cache_bytes=_RETAINED if arm[0] == 'B' and i != 6 else 0,
                        first_ns=100 + i, elapsed_ns=200 + i)
            rows.append(dict(ids=ids, text=self.reference.decode(ids), prompt_tokens=16, completion_tokens=1,
                             finish_reason='stop', stop_id=_EOT, session=meta))
        return rows

    def check(self, *arms, grade=False):
        arms = arms or _ORDER
        return oracle.check(self.diagnostic, {arm: bundle(self.rows[arm]) for arm in arms},
                            self.reference, grade=grade)

    def test_prefix_and_cross_branch_difference(self):
        self.assertIsNone(self.check('A1', 'B1')['difference'])
        with self.assertRaises(ValueError):
            self.check('A1', 'B2')
        self.rows['B1'][2].update(ids=[11], text='alternate')
        result = self.check()
        self.assertEqual(result['difference'], dict(left='A1', right='B1', control_request=2,
                                                    request=2, field='ids', position=0))
        self.assertIsNone(result['coding'])
        with self.assertRaises(ValueError):
            self.check(grade=True)
        self.grader.assert_not_called()

    def test_reset_cursor_capture_and_reuse_accounting(self):
        mutations = ((6, 'cache_bytes', _RETAINED), (6, 'committed', 18),
                     (0, 'captured_bytes', 0), (0, 'restored_bytes', 2 * _IMAGE),
                     (1, 'reused', 0), (1, 'restored_bytes', _IMAGE),
                     (5, 'cache_bytes', 0), (7, 'captured_bytes', _RETAINED),
                     (8, 'restored_bytes', 0), (12, 'pending', 30))
        for ordinal, field, value in mutations:
            with self.subTest(ordinal=ordinal, field=field):
                self.rows['B1'] = self.make_rows('B1')
                self.rows['B1'][ordinal]['session'][field] = value
                with self.assertRaises(ValueError):
                    self.check('A1', 'B1')
        self.rows['B1'] = self.make_rows('B1')
        self.rows['B1'][6].update(ids=[11], text='alternate')
        with self.assertRaises(ValueError):
            self.check('A1', 'B1')
        self.grader.assert_not_called()

    def test_changed_token_or_incomplete_panel_never_grades(self):
        self.diagnostic['specs']['A1']['requests'][0]['prompt_ids'][0] = 101
        with self.assertRaises(ValueError):
            self.check(grade=True)
        self.grader.assert_not_called()
        self.diagnostic['specs']['A1']['requests'][0]['prompt_ids'][0] = 100
        with self.assertRaises(ValueError):
            self.check('A1', 'B1', grade=True)
        self.grader.assert_not_called()

    def test_grade_once_per_named_reply_and_validate_complete_identity(self):
        with patch.object(oracle, 'monotonic_ns', side_effect=range(24)):
            result = self.check(grade=True)
        cases = [case for case in repairs.CASES if case is not None]
        expected_calls = [(domain, name, self.rows['A1'][i]['text'])
                          for i, case in enumerate(repairs.CASES) if case is not None
                          for domain, name in (case,)]
        self.assertEqual([call.args for call in self.grader.call_args_list], expected_calls)
        self.assertEqual([(v['domain'], v['name']) for v in result['coding']], cases)
        self.assertTrue(all(v['elapsed_ns'] == 1 for v in result['coding']))
        oracle.validate_grade(result['coding'])
        for mutate in ('missing', 'identity', 'checks', 'extra'):
            verdict = deepcopy(result['coding'])
            if mutate == 'missing':
                verdict.pop()
            elif mutate == 'identity':
                verdict[0]['name'] = verdict[1]['name']
            elif mutate == 'checks':
                verdict[0]['holdout'] = False
            else:
                verdict[0]['unexpected'] = True
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                oracle.validate_grade(verdict)
        self.assertIsNone(self.check()['coding'])
        self.assertEqual(self.grader.call_count, 12)


if __name__ == '__main__':
    unittest.main()
