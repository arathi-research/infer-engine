"""Portable payback evidence and grading tests without worker processes."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import native_coding
import native_payback_inputs as payback
import native_payback_oracle as oracle


_ORDER = ('A1', 'B1', 'B2', 'A2')
_MARKER = 'abcdef123456'
_IMAGE, _RETAINED = 1024, 2048


class Tokenizer:
    def decode(self, ids):
        return ''.join({10: 'The sum is 42', 11: 'alternate', 12: _MARKER}.get(i, f'reply-{i}') for i in ids)


def bundle(rows):
    return {'output': ''.join(json.dumps(row) + '\n' for row in rows).encode()}


class PaybackOracle(unittest.TestCase):
    def setUp(self):
        self.reference = object.__new__(native_coding.Reference)
        self.reference._tokenizer = Tokenizer()
        self.diagnostic = dict(
            marker=_MARKER,
            requests={arm: [dict(op=('reset' if i in (3, 7) else
                                     'split' if arm == 'A' else
                                     'save' if i in (0, 4, 8) else 'reuse'),
                                 cut=0 if i in (3, 7) else (8, 384, 752)[min(i // 4, 2)])
                            for i in range(13)] for arm in ('A', 'B')},
            specs={arm: dict(requests=[dict(prompt_ids=[100] * (16 if i in (3, 7) else 800),
                                             max_tokens=24 if i in (3, 7) else 512)
                                       for i in range(13)]) for arm in _ORDER})
        frozen = deepcopy(self.diagnostic)

        def check_plan(diag, reference):
            if diag != frozen or reference is not self.reference:
                raise ValueError('payback plan drift')

        plan = patch.object(payback, 'check_plan', side_effect=check_plan)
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
            task = (i % 4) if i < 11 else 2
            ids = [10 if i in (3, 7) else 30 + task]
            capture = arm[0] == 'B' and i in (0, 4, 8)
            hit = arm[0] == 'B' and i in (1, 2, 5, 6, 9, 10, 12)
            request = self.diagnostic['requests'][arm[0]][i]
            prompt = len(self.diagnostic['specs'][arm]['requests'][i]['prompt_ids'])
            meta = dict(op=request['op'], committed=prompt + 1, pending=None,
                        reused=request['cut'] if hit else 0,
                        captured_bytes=_IMAGE if capture else 0,
                        restored_bytes=2 * _IMAGE if hit else 0,
                        cache_bytes=_RETAINED if arm[0] == 'B' and i not in (3, 7) else 0,
                        first_ns=100 + i, elapsed_ns=200 + i)
            rows.append(dict(ids=ids, text=self.reference.decode(ids), prompt_tokens=prompt, completion_tokens=1,
                             finish_reason='stop', stop_id=248046, session=meta))
        return rows

    def check(self, *arms, grade=False):
        return oracle.check(self.diagnostic, {arm: bundle(self.rows[arm]) for arm in (arms or _ORDER)},
                            self.reference, grade=grade)

    def test_prefix_and_cross_cut_mismatches(self):
        self.assertIsNone(self.check('A1', 'B1')['difference'])
        with self.assertRaises(ValueError):
            self.check('A1', 'B2')
        self.rows['A1'][5].update(ids=[11], text='alternate')
        self.assertEqual(self.check('A1')['difference'],
                         dict(left='A1', right='A1', control_request=1, request=5, field='ids', position=0))
        with self.assertRaises(ValueError):
            self.check(grade=True)
        self.grader.assert_not_called()

    def test_revision_miss_retention_hit_and_resets(self):
        for ordinal, field, value in ((3, 'cache_bytes', _RETAINED), (7, 'cache_bytes', _RETAINED),
                                      (11, 'cache_bytes', 0), (11, 'reused', 8),
                                      (11, 'restored_bytes', 2 * _IMAGE), (11, 'captured_bytes', _IMAGE),
                                      (12, 'restored_bytes', 0), (12, 'cache_bytes', 0),
                                      (9, 'reused', 0), (8, 'captured_bytes', 0)):
            with self.subTest(ordinal=ordinal, field=field):
                self.rows['B1'] = self.make_rows('B1')
                self.rows['B1'][ordinal]['session'][field] = value
                with self.assertRaises(ValueError):
                    self.check('A1', 'B1')
        self.rows['B1'] = self.make_rows('B1')
        self.rows['B1'][11].update(ids=[11], text='alternate')
        self.assertEqual(self.check()['difference']['control_request'], 11)
        self.grader.assert_not_called()

    def test_marker_reset_and_length_are_rejected(self):
        for ordinal, ids, text in ((0, [12], _MARKER), (3, [11], 'alternate'), (7, [11], 'alternate')):
            with self.subTest(ordinal=ordinal):
                self.rows['A1'] = self.make_rows('A1')
                self.rows['A1'][ordinal].update(ids=ids, text=text)
                with self.assertRaises(ValueError):
                    self.check('A1')
        self.rows['A1'] = self.make_rows('A1')
        row = self.rows['A1'][0]
        row.update(ids=[30] * 512, text='reply-30' * 512, completion_tokens=512,
                   finish_reason='length', stop_id=None)
        row['session'].update(committed=row['prompt_tokens'] + 511, pending=30)
        with self.assertRaises(ValueError):
            self.check('A1')

    def test_grade_once_only_on_full_equal_panel(self):
        with self.assertRaises(ValueError):
            self.check('A1', 'B1', grade=True)
        self.grader.assert_not_called()
        with patch.object(oracle, 'monotonic_ns', side_effect=range(6)):
            result = self.check(grade=True)
        self.assertEqual([call.args for call in self.grader.call_args_list],
                         [(domain, name, self.rows['A1'][i]['text'])
                          for i, (domain, name) in enumerate(payback.CASES)])
        oracle.validate_grade(result['coding'])
        for change in ('missing', 'identity', 'checks', 'extra'):
            verdict = deepcopy(result['coding'])
            if change == 'missing':
                verdict.pop()
            elif change == 'identity':
                verdict[0]['name'] = verdict[1]['name']
            elif change == 'checks':
                verdict[0]['holdout'] = False
            else:
                verdict[0]['extra'] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                oracle.validate_grade(verdict)
        self.assertIsNone(self.check()['coding'])
        self.assertEqual(self.grader.call_count, 3)


if __name__ == '__main__':
    unittest.main()
