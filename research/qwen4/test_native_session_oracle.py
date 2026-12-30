"""Portable session oracle fixtures with no worker, model or grader processes."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import native_coding
import native_session_oracle as oracle


_ORDER = ('A1', 'B1', 'B2', 'A2')
_A = ('split', 'split', 'split', 'split', 'split', 'reset', 'replay',
      'reset', 'replay', 'split', 'split', 'split', 'reset')
_B = ('restore', 'reuse', 'reuse', 'reuse', 'reuse', 'reset', 'append',
      'reset', 'append', 'reuse', 'save', 'reuse', 'reset')
_CAPS = (24, 24, 24, 24, 24, 24, 8, 1, 8, 24, 16, 16, 24)
_PROMPTS = (17, 17, 19, 17, 17, 17, 1, 17, 2, 17, 1036, 1036, 17)
_CUTS = (8, 8, 8, 8, 8, 0, 0, 0, 0, 8, 960, 960, 0)
_COMMITTED = (20, 20, 20, 20, 20, 20, 23, 17, 27, 20, 1038, 1038, 20)
_MARKER = 'abcdef123456'
_SUBMISSION = 'private fixture submission'
_SMALL, _LARGE, _CHARGE = 1 << 20, 10 << 20, 20 << 10
_EOT = 248046


class Tokenizer:
    def decode(self, ids):
        fragments = {10: 'The', 11: ' sum is ', 12: '42', 13: _MARKER, 14: ' +', 15: ' one',
                     30: 'private fixture ', 31: 'submission', 32: 'alternate ', 33: 'response'}
        return ''.join(fragments.get(i, '.') for i in ids)


def _rows(mode, decode):
    arithmetic = [10, 11, 12]
    repair = [30, 31]
    picks = (arithmetic, arithmetic, [13], arithmetic, arithmetic, arithmetic, [14, 15],
             [10], list(range(20, 28)), arithmetic, repair, repair, arithmetic)
    ops = _A if mode == 'A' else _B
    rows = []
    for i, ids in enumerate(picks):
        length = i in (7, 8)
        size = (_SMALL if i < 5 else _LARGE if i in (10, 11) else 0) if mode == 'B' else 0
        hit = mode == 'B' and i in (0, 1, 3, 11)
        meta = dict(op=ops[i], committed=_COMMITTED[i], pending=ids[-1] if length else None,
                    reused=_CUTS[i] if hit else 0, captured_bytes=size if i in (0, 10) else 0,
                    restored_bytes=2 * size if hit else 0, cache_bytes=size + _CHARGE if size else 0,
                    first_ns=100 + i, elapsed_ns=200 + i)
        rows.append(dict(text=decode(ids), ids=ids.copy(), prompt_tokens=_PROMPTS[i],
                         completion_tokens=len(ids), finish_reason='length' if length else 'stop',
                         stop_id=None if length else _EOT, session=meta))
    return rows


def _bundle(rows):
    return dict(output=''.join(json.dumps(row) + '\n' for row in rows).encode())


class SessionOracle(unittest.TestCase):
    def setUp(self):
        self.reference = object.__new__(native_coding.Reference)
        self.reference._tokenizer = Tokenizer()
        tokens = [dict(prompt_ids=[100] * count, max_tokens=cap) for count, cap in zip(_PROMPTS, _CAPS)]
        self.diagnostic = dict(marker=_MARKER,
                               requests={mode: [dict(op=op, cut=cut) for op, cut in zip(ops, _CUTS)]
                                         for mode, ops in (('A', _A), ('B', _B))},
                               specs={arm: dict(requests=tokens) for arm in _ORDER})
        canonical = deepcopy(self.diagnostic)

        def check_plan(diag, reference):
            if diag != canonical or reference is not self.reference:
                raise ValueError('session plan drift')

        plan = patch.object(oracle.sessions, 'check_plan', side_effect=check_plan)
        plan.start()
        self.addCleanup(plan.stop)
        grader = patch.object(native_coding, '_grade_submission',
                              return_value=({}, dict(checks=2, primary=True, holdout=True, verified=True)))
        self.grader = grader.start()
        self.addCleanup(grader.stop)
        self.rows = {arm: _rows(arm[0], self.reference.decode) for arm in _ORDER}

    def check(self, *arms, grade=False):
        selected = arms or _ORDER
        return oracle.check(self.diagnostic, {arm: _bundle(self.rows[arm]) for arm in selected},
                            self.reference, grade=grade)

    def test_partial_arms_cannot_run_checks(self):
        observed = self.check('A1', 'B1', 'B2')
        self.assertIsNone(observed['difference'])
        self.assertIsNone(observed['coding'])
        self.assertEqual(list(observed['metrics']['arms']), list(_ORDER[:3]))
        with self.assertRaisesRegex(ValueError, 'full exact comparison'):
            self.check('A1', 'B1', 'B2', grade=True)
        for arms in (('B1',), ('A1', 'B2'), ('A1', 'B1', 'A2'), ('A1', 'B1', 'A2', 'B2')):
            with self.subTest(arms=arms), self.assertRaisesRegex(ValueError, 'arm order'):
                self.check(*arms)
        self.grader.assert_not_called()

    def test_wrong_operation_and_noncanonical_plan(self):
        self.rows['B1'][6]['session']['op'] = 'replay'
        with self.assertRaisesRegex(ValueError, 'operation or partition'):
            self.check('A1', 'B1')
        self.diagnostic['requests']['B'][6]['op'] = 'replay'
        with self.assertRaisesRegex(ValueError, 'plan drift'):
            self.check('A1', 'B1', grade=True)
        self.grader.assert_not_called()

    def test_short_extra_and_duplicate_records_are_not_divergences(self):
        rows = self.rows['A1']
        data = _bundle(rows)['output']
        invalid = (_bundle(rows[:-1])['output'], data + b'{}\n', data[:-1],
                   data.replace(b'"op": "split"', b'"op": "split", "op": "split"', 1))
        for output in invalid:
            with self.subTest(n=len(output)), self.assertRaisesRegex(ValueError, 'JSONL records'):
                oracle.check(self.diagnostic, {'A1': {'output': output}}, self.reference, grade=True)
        self.grader.assert_not_called()

    def test_malformed_cursor_scope_transfer_elapsed_and_reset(self):
        bad = ((6, 'committed', 24),  # A previous stop is not a pending token.
               (8, 'committed', 26),  # A previous length's pending token really is consumed.
               (8, 'pending', 26), (7, 'pending', 10.0), (12, 'committed', 1038),
               (0, 'restored_bytes', 2 * _SMALL - 1), (10, 'captured_bytes', _LARGE + _CHARGE),
               (11, 'restored_bytes', -1), (10, 'restored_bytes', 2 * _LARGE),
               (2, 'reused', 8), (4, 'reused', 8), (9, 'reused', 8), (1, 'reused', 0),
               (3, 'cache_bytes', _SMALL + _CHARGE + 1), (5, 'cache_bytes', _SMALL + _CHARGE),
               (12, 'cache_bytes', _LARGE + _CHARGE), (5, 'op', 'split'),
               (2, 'elapsed_ns', True), (2, 'first_ns', 203), (5, 'elapsed_ns', 145 * 10**9))
        for i, key, value in bad:
            with self.subTest(row=i, field=key):
                self.rows['B1'] = _rows('B', self.reference.decode)
                self.rows['B1'][i]['session'][key] = value
                with self.assertRaises(ValueError):
                    self.check(grade=True)
        self.grader.assert_not_called()

    def test_terminal_and_text_are_authenticated_without_leaking_controls(self):
        row = self.rows['A1'][6]
        row['ids'] = [13, 15]
        row['text'] = self.reference.decode(row['ids'])
        with self.assertRaisesRegex(ValueError, '^private marker present outside its session control$'):
            self.check('A1')
        row['ids'], row['text'] = [14, 15], 'forged'
        with self.assertRaisesRegex(ValueError, 'output or decoding'):
            self.check('A1')
        row['text'] = self.reference.decode(row['ids'])
        row['stop_id'] = float(_EOT)
        with self.assertRaisesRegex(ValueError, 'invalid session terminal'):
            self.check('A1')
        self.grader.assert_not_called()

    def test_changed_valid_responses_report_first_mismatch_arm(self):
        for i in (10, 11):
            self.rows['B1'][i].update(ids=[32, 33], text='alternate response')
        self.rows['B2'][6].update(ids=[15, 14], text=' one +')
        observed = self.check()
        self.assertEqual(observed['difference'], dict(left='A1', right='B1', request=10, control_request=10,
                                                      field='ids', position=0))
        self.assertIsNone(observed['coding'])
        with self.assertRaisesRegex(ValueError, 'full exact comparison'):
            self.check(grade=True)
        self.grader.assert_not_called()

    def test_repair_reuse_must_match_cold_terminal_even_in_first_arm(self):
        self.rows['A1'][11]['stop_id'] = 248044
        self.assertEqual(self.check('A1')['difference'],
                         dict(left='A1', right='A1', request=11, control_request=10, field='stop_id'))

    def test_same_mode_transfer_drift_and_timing_tolerance(self):
        self.rows['B2'][10]['session']['elapsed_ns'] += 20
        self.assertIsNone(self.check()['difference'])
        self.rows['B2'][10]['session']['captured_bytes'] += 1
        self.rows['B2'][11]['session']['restored_bytes'] += 2
        self.assertEqual(self.check()['difference'],
                         dict(left='B1', right='B2', request=10, control_request=10, field='captured_bytes'))

    def test_one_live_grade_and_no_grader_on_replay(self):
        with patch.object(oracle, 'monotonic_ns', side_effect=(30, 730)):
            final = self.check(grade=True)
        self.grader.assert_called_once_with(*native_coding.CASE, _SUBMISSION)
        self.assertEqual(final['coding'], dict(checks=2, primary=True, holdout=True, verified=True,
                                                elapsed_ns=700))
        replay = self.check()
        self.grader.assert_called_once()
        self.assertEqual(replay, dict(final, coding=None))
        arms = final['metrics']['arms']
        self.assertEqual(arms['B1']['rows'][11]['first_ns'], 111)
        self.assertEqual(arms['B1']['rows'][11]['elapsed_ns'], 211)
        self.assertEqual(arms['B1']['rows'][11]['reused'], 960)
        self.assertEqual(arms['B1']['elapsed_ns'], sum(range(200, 213)))
        encoded = json.dumps(final, allow_nan=False)
        for text in (_MARKER, _SUBMISSION, '"text"', '"ids"', '"pending"', '"stop_id"', 'sha256'):
            self.assertNotIn(text, encoded)
        self.assertEqual(oracle.verified_rates(replay['metrics'], final['coding'])['B1'],
                         dict(cold=3600 * 10**9 / 910, warm=3600 * 10**9 / 911))


if __name__ == '__main__':
    unittest.main()
