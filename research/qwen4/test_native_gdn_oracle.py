"""Portable adversarial cases for the host/device checkpoint comparison."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import native_coding
import native_gdn_inputs as inputs
import native_gdn_oracle as oracle
import native_session_oracle as session


_ORDER = ('A1', 'B1', 'B2', 'A2')
_STARTS = (0, 4, 8)
_HITS = (1, 2, 5, 6, 9, 10, 12)
_RESETS = (3, 7)
_MARKER = 'abcdef123456'
_GDN, _VRAM = 65_863_680, 65_994_756


class Tokenizer:
    def decode(self, ids):
        return ''.join({10: 'The sum is 42', 11: 'changed', 12: _MARKER}.get(i, f'repair-{i}') for i in ids)


def bundle(rows):
    return {'output': ''.join(json.dumps(row) + '\n' for row in rows).encode()}


class GdnOracle(unittest.TestCase):
    def setUp(self):
        self.reference = object.__new__(native_coding.Reference)
        self.reference._tokenizer = Tokenizer()
        requests = [dict(op='reset' if i in _RESETS else 'save' if i in _STARTS else 'reuse',
                         cut=0 if i in _RESETS else (8, 384, 1240)[min(i // 4, 2)]) for i in range(13)]
        self.diagnostic = dict(
            marker=_MARKER,
            requests={arm: deepcopy(requests) for arm in ('A', 'B')},
            specs={arm: dict(requests=[dict(prompt_ids=[100] * (16 if i in _RESETS else 1500),
                                             max_tokens=24 if i in _RESETS else 512)
                                       for i in range(13)]) for arm in _ORDER})
        frozen = deepcopy(self.diagnostic)

        def check_plan(diag, _reference):
            if diag != frozen:
                raise ValueError('GDN plan drift')

        plan = patch.object(inputs, 'check_plan', side_effect=check_plan)
        plan.start()
        self.addCleanup(plan.stop)
        self.rows = {arm: self.make_rows(arm) for arm in _ORDER}
        public_content = []
        for row in self.rows['A1']:
            record = {key: value for key, value in row.items() if key != 'session'}
            record.update(committed=row['session']['committed'], pending=row['session']['pending'])
            public_content.append(record)
        digest = patch.object(oracle, '_OUTPUT_SHA', guard.digest(public_content))
        digest.start()
        self.addCleanup(digest.stop)
        grader = patch.object(native_coding, '_grade_submission',
                              return_value=({}, dict(checks=2, primary=True, holdout=True, verified=True)))
        self.grader = grader.start()
        self.addCleanup(grader.stop)

    def make_rows(self, arm):
        device = arm[0] == 'B'
        rows = []
        for i, request in enumerate(self.diagnostic['requests'][arm[0]]):
            reset, save, hit = i in _RESETS, i in _STARTS, i in _HITS
            cut = request['cut']
            gpu = _VRAM if device and not reset else 0
            payload = 66_168_872 + 9_440 * cut - (_GDN if device else 0)
            ids = [10 if reset else 30 + (2 if i >= 11 else i % 4)]
            prompt = len(self.diagnostic['specs'][arm]['requests'][i]['prompt_ids'])
            timer = 4 + _ORDER.index(arm)
            meta = dict(op=request['op'], committed=prompt + 1, pending=None,
                        reused=cut if hit else 0, captured_bytes=payload if save else 0,
                        restored_bytes=2 * payload if hit else 0,
                        cache_bytes=0 if reset else payload + gpu + 20_000 + 4 * cut,
                        first_ns=100 + i, elapsed_ns=200 + i, gdn_mode='device' if device else 'host',
                        capture_ns=timer if save else 0, restore_ns=timer if hit or i == 11 else 0,
                        gdn_device_bytes=gpu, gdn_d2d_bytes=_GDN if device and (save or hit) else 0,
                        gdn_status_bytes=(4 * (int(save) + 2 * int(hit))) if device else 0)
            rows.append(dict(ids=ids, text=self.reference.decode(ids), prompt_tokens=prompt, completion_tokens=1,
                             finish_reason='stop', stop_id=248046, session=meta))
        return rows

    def check(self, *arms, grade=False, reference=None):
        return oracle.check(self.diagnostic, {arm: bundle(self.rows[arm]) for arm in (arms or _ORDER)},
                            self.reference if reference is None else reference, grade=grade)

    def test_equal_host_and_device_prefix_has_both_real_capture_paths(self):
        result = self.check('A1', 'B1')
        self.assertIsNone(result['difference'])
        self.assertIsNone(result['coding'])
        a, b = [result['metrics']['arms'][arm]['rows'] for arm in ('A1', 'B1')]
        self.assertEqual(a[0]['captured_bytes'] - b[0]['captured_bytes'], _GDN)
        self.assertEqual(a[1]['restored_bytes'] - b[1]['restored_bytes'], 2 * _GDN)
        self.assertEqual(b[8]['gdn_status_bytes'], 4)
        self.assertEqual(b[9]['gdn_status_bytes'], 8)
        self.assertEqual(b[11]['gdn_device_bytes'], _VRAM)
        self.assertEqual(b[11]['gdn_d2d_bytes'], 0)
        self.assertGreater(b[11]['restore_ns'], 0)
        self.assertEqual(b[12]['reused'], 1240)
        self.assertIsNone(self.check()['difference'])
        self.grader.assert_not_called()

    def test_malformed_or_partial_output_cannot_be_graded(self):
        raw = bundle(self.rows['A1'])['output']
        for bad in (raw[:-1], raw[:raw.rindex(b'\n', 0, -1) + 1], raw + b'{}\n',
                    raw.replace(b'"op":', b'"op":"save","op":', 1), raw.decode()):
            panel = {arm: bundle(self.rows[arm]) for arm in _ORDER}
            panel['A1']['output'] = bad
            with self.subTest(kind=type(bad)), self.assertRaises(ValueError):
                oracle.check(self.diagnostic, panel, self.reference, grade=True)
        for arms in (('B1',), ('A1', 'B2'), ('A1', 'B1')):
            with self.subTest(arms=arms), self.assertRaises(ValueError):
                self.check(*arms, grade=True)
        with self.assertRaises(ValueError):
            self.check(grade=1)
        with self.assertRaises(ValueError):
            self.check(grade=True, reference=Tokenizer())
        self.grader.assert_not_called()

    def test_gdn_fields_are_exact_and_historical_schema_stays_closed(self):
        for arm, i, updates in (
                ('A1', 0, dict(gdn_mode='device')), ('B1', 8, dict(gdn_mode='host')),
                ('A1', 0, dict(gdn_d2d_bytes=_GDN)), ('A1', 1, dict(gdn_status_bytes=8)),
                ('B1', 3, dict(gdn_device_bytes=False)), ('B1', 0, dict(gdn_device_bytes=_GDN)),
                ('B1', 4, dict(gdn_status_bytes=4.0)), ('B1', 5, dict(gdn_status_bytes=4)),
                ('B1', 8, dict(gdn_d2d_bytes=0)), ('B1', 9, dict(gdn_d2d_bytes=2 * _GDN)),
                ('B1', 11, dict(gdn_d2d_bytes=_GDN)), ('B1', 11, dict(gdn_status_bytes=4)),
                ('B1', 12, dict(gdn_status_bytes=0)), ('B1', 0, dict(unplanned=True))):
            with self.subTest(arm=arm, row=i, updates=updates):
                with patch.dict(self.rows[arm][i]['session'], updates), self.assertRaises(ValueError):
                    self.check('A1', 'B1')
        self.rows['B1'][1]['session'].pop('gdn_status_bytes')
        with self.assertRaises(ValueError):
            self.check('A1', 'B1')
        with self.assertRaisesRegex(ValueError, 'unexpected object fields'):
            session._read('A1', bundle(self.rows['A1']), self.diagnostic, self.reference)
        self.grader.assert_not_called()

    def test_wrong_hit_scope_or_retention_rejects_both_placements(self):
        for arm in ('A1', 'B1'):
            rows = self.rows[arm]
            for i, updates in ((0, dict(captured_bytes=0)), (3, dict(cache_bytes=rows[0]['session']['cache_bytes'])),
                               (5, dict(reused=8)), (9, dict(restored_bytes=1)), (10, dict(reused=0)),
                               (11, dict(cache_bytes=0)), (11, dict(reused=1240)), (11, dict(restored_bytes=1)),
                               (11, dict(captured_bytes=1)), (12, dict(cache_bytes=0)),
                               (12, dict(restored_bytes=0))):
                with self.subTest(arm=arm, row=i, updates=updates):
                    with patch.dict(rows[i]['session'], updates), self.assertRaises(ValueError):
                        self.check('A1', 'B1')
        with patch.dict(self.rows['B1'][11]['session'], gdn_device_bytes=0), self.assertRaises(ValueError):
            self.check('A1', 'B1')

    def test_cache_charge_bounded_and_differs_only_by_device_overhead(self):
        for arm in ('B1', 'A2'):
            self.rows[arm] = self.make_rows(arm)
            for row in self.rows[arm][8:]:
                row['session']['cache_bytes'] += 1
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, 'combined charge'):
                self.check(*_ORDER[:_ORDER.index(arm) + 1])
            self.rows[arm] = self.make_rows(arm)
        for row in self.rows['A1'][:3]:
            row['session']['cache_bytes'] += 1 << 20
        with self.assertRaisesRegex(ValueError, 'retained charge'):
            self.check('A1')

    def test_checkpoint_timing_operations_and_worker_bound(self):
        for i, updates in ((0, dict(capture_ns=True)), (0, dict(capture_ns=0)), (0, dict(capture_ns=101)),
                           (0, dict(capture_ns=100, restore_ns=1)), (1, dict(capture_ns=False)),
                           (1, dict(restore_ns=0)), (3, dict(restore_ns=-1)), (7, dict(restore_ns=1)),
                           (11, dict(restore_ns=0)), (11, dict(restore_ns=3.0)),
                           (11, dict(first_ns=200, elapsed_ns=199)), (12, dict(elapsed_ns=float('inf')))):
            with self.subTest(row=i, updates=updates):
                with patch.dict(self.rows['B1'][i]['session'], updates), self.assertRaises(ValueError):
                    self.check('A1', 'B1')
        for row in self.rows['B1']:
            row['session']['elapsed_ns'] = 12 * 10**9
        with self.assertRaisesRegex(ValueError, 'exceed worker bound'):
            self.check('A1', 'B1')

    def test_first_and_later_pairwise_divergences_prefer_bounded_positions(self):
        self.rows['A1'][5].update(ids=[11], text='changed')
        self.assertEqual(self.check('A1')['difference'],
                         dict(left='A1', right='A1', control_request=1, request=5, field='ids', position=0))
        self.rows['A1'] = self.make_rows('A1')
        self.rows['B2'][9]['stop_id'] = 248044
        self.assertEqual(self.check('A1', 'B1', 'B2')['difference'],
                         dict(left='A1', right='B2', control_request=9, request=9, field='stop_id'))
        with self.assertRaises(ValueError):
            self.check(grade=True)
        self.grader.assert_not_called()

    def test_common_mode_drift_rejects_even_complete_equal_arms(self):
        for arm in _ORDER:
            for i in _STARTS:
                self.rows[arm][i].update(ids=[11], text='changed')
        expected = dict(left='reference', right='A1', field='output_digest')
        self.assertEqual(self.check('A1')['difference'], expected)
        self.assertEqual(self.check()['difference'], expected)
        with self.assertRaises(ValueError):
            self.check(grade=True)
        self.grader.assert_not_called()

    def test_reset_marker_and_cursor_controls_are_independent_of_pairwise_equality(self):
        for i, updates in ((3, dict(ids=[11], text='changed')), (7, dict(stop_id=248044)),
                           (0, dict(ids=[12], text=_MARKER)), (8, dict(completion_tokens=True))):
            with self.subTest(row=i, updates=updates):
                with patch.dict(self.rows['A1'][i], updates), self.assertRaises(ValueError):
                    self.check('A1')
        with patch.dict(self.rows['A1'][12]['session'], pending=False), self.assertRaises(ValueError):
            self.check('A1')

    def test_exactly_three_unique_checks_only_on_authorized_equal_evidence(self):
        panel = {arm: bundle(self.rows[arm]) for arm in _ORDER}
        saved = deepcopy(panel)
        with patch.object(oracle, 'monotonic_ns', side_effect=(1, 3, 4, 9, 10, 17)):
            result = oracle.check(self.diagnostic, panel, self.reference, grade=True)
        self.assertEqual([call.args for call in self.grader.call_args_list],
                         [(domain, name, self.rows['A1'][i]['text']) for i, (domain, name) in enumerate(inputs.CASES)])
        self.assertEqual([row['elapsed_ns'] for row in result['coding']], [2, 5, 7])
        self.assertEqual(panel, saved)
        self.assertIsNone(self.check()['coding'])
        self.assertEqual(self.grader.call_count, 3)
        for updates in (dict(checks=True), dict(checks=2.0), dict(checks=3),
                        dict(verified=1), dict(holdout=False), dict(elapsed_ns=0)):
            verdict = deepcopy(result['coding'])
            verdict[0].update(updates)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                oracle.validate_grade(verdict)
        with self.assertRaises(ValueError):
            oracle.validate_grade(result['coding'][:-1])


if __name__ == '__main__':
    unittest.main()
