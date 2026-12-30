"""Exercise the saved-prefix qualification checks without private answers."""

from copy import deepcopy
import json
import unittest
from unittest.mock import call, patch

import deep256_campaign_guard as guard
import native_coding
import native_inputs
import native_qualify_oracle as oracle
import native_repair_inputs as repairs


_ORDER = ('A1', 'B1', 'B2', 'A2')
_MARKER = 'abcdef123456'
_EOT = 248046
_PROMPTS = (901, 909, 913, 915, 917, 921, 9, 837, 839, 841, 845, 849, 892)
_HITS = (1, 2, 3, 4, 5, 8, 9, 10, 11, 12)
_SAVES = (0, 7)


class Tokenizer:
    def decode(self, ids):
        return ''.join(native_inputs._ANSWER if token == 10 else f'synthetic-answer-{token}'
                       for token in ids)


class QualifyOracle(unittest.TestCase):
    def setUp(self):
        self.reference = object.__new__(native_coding.Reference)
        self.reference._tokenizer = Tokenizer()
        requests = [dict(op='reset' if i == 6 else 'save' if i in _SAVES else 'reuse',
                         cut=744 if i < 6 else 512 if i > 6 else 0)
                    for i in range(len(_PROMPTS))]
        specs = [dict(prompt_ids=[100] * count, max_tokens=24 if i == 6 else 512)
                 for i, count in enumerate(_PROMPTS)]
        self.diagnostic = dict(marker=_MARKER,
                               requests={arm: deepcopy(requests) for arm in ('A', 'B')},
                               specs={arm: dict(requests=deepcopy(specs)) for arm in _ORDER})
        frozen = deepcopy(self.diagnostic)

        def check_plan(diagnostic, _reference):
            if diagnostic != frozen:
                raise ValueError('synthetic qualification plan drift')

        self.enterContext(patch.object(oracle.inputs, 'check_plan', side_effect=check_plan))
        self.rows = {arm: self.make_rows(arm) for arm in _ORDER}
        output = [dict({key: value for key, value in row.items() if key != 'session'},
                       committed=row['session']['committed'], pending=row['session']['pending'])
                  for row in self.rows['A1']]
        self.enterContext(patch.object(oracle, '_OUTPUT_SHA', guard.digest(output)))
        self.grader = self.enterContext(patch.object(native_coding, '_grade_submission'))

    def make_rows(self, arm):
        rows = []
        timer = 4 + _ORDER.index(arm)
        for i, (prompt, request) in enumerate(zip(_PROMPTS, self.diagnostic['requests'][arm[0]], strict=True)):
            reset, save, hit = i == 6, i in _SAVES, i in _HITS
            cut = request['cut']
            reused = cut if hit else 0
            # Both saved prefixes are aligned; the independent tail need not be.
            full, tail = divmod(prompt - reused, 8)
            widths = [0] * 7 + [full]
            if tail:
                widths[tail - 1] = 1
            windows = full + bool(tail)
            jobs = i + (2 if arm[0] == 'A' else 1)
            first = dict(slots=4096 if arm[0] == 'A' else 8192, widths=widths, windows=windows,
                         calls=40 * windows, cpu_jobs=jobs, cpu_rows=2 * jobs,
                         gpu_rows=320 * (prompt - reused) - 2 * jobs, run_ns=3 * timer,
                         doorbell_ns=timer, dispatch_ns=timer, commit_ns=timer, wait_ns=timer,
                         wait_calls=1 if reset else 2, reset_ns=timer)
            ids = [10 if reset else 30 + i]
            image = 66_168_872 + 9_440 * cut
            meta = dict(op=request['op'], committed=prompt + 1, pending=None, first=first,
                        reused=reused, captured_bytes=image if save else 0,
                        restored_bytes=2 * image if hit else 0,
                        cache_bytes=0 if reset else image + 20_000 + 4 * cut,
                        first_ns=100 + i + timer, elapsed_ns=200 + i + timer, gdn_mode='host',
                        capture_ns=timer if save else 0, restore_ns=timer if hit else 0,
                        gdn_device_bytes=0, gdn_d2d_bytes=0, gdn_status_bytes=0)
            rows.append(dict(ids=ids, text=self.reference.decode(ids), prompt_tokens=prompt,
                             completion_tokens=1, finish_reason='stop', stop_id=_EOT, session=meta))
        return rows

    def check(self, *arms, grade=False, reference=None):
        bundles = {arm: {'output': ''.join(json.dumps(row) + '\n' for row in self.rows[arm]).encode()}
                   for arm in arms or _ORDER}
        return oracle.check(self.diagnostic, bundles, self.reference if reference is None else reference,
                            grade=grade)

    def test_exact_saved_prefix_panel_accepts_placement_work_and_repeat_time_variation(self):
        self.assertIsNone(self.check('A1', 'B1')['difference'])
        result = self.check()
        self.assertIsNone(result['difference'])
        metrics = result['metrics']['arms']
        for arm, observed in metrics.items():
            with self.subTest(arm=arm):
                rows = observed['rows']
                self.assertEqual(sum(row['prompt_tokens'] for row in rows), 10_588)
                self.assertEqual(sum(row['reused'] for row in rows), 6_280)
                self.assertEqual([i for i, row in enumerate(rows) if row['restored_bytes']], list(_HITS))
                self.assertEqual([i for i, row in enumerate(rows) if row['captured_bytes']], list(_SAVES))
                self.assertEqual(rows[6]['cache_bytes'], 0)
                self.assertEqual(observed['elapsed_ns'], sum(200 + i + 4 + _ORDER.index(arm) for i in range(13)))
        self.assertLess(metrics['B1']['rows'][12]['first']['cpu_rows'],
                        metrics['A1']['rows'][12]['first']['cpu_rows'])
        self.assertNotEqual(metrics['B1']['rows'][12]['first']['run_ns'],
                            metrics['B2']['rows'][12]['first']['run_ns'])
        self.grader.assert_not_called()

    def test_bad_cache_cursor_routing_or_times_block_grading(self):
        mutations = (
            (1, 'reused', 0), (11, 'restored_bytes', 0), (8, 'gdn_mode', 'device'),
            (7, 'gdn_device_bytes', 65_994_756), (12, 'gdn_status_bytes', 8),
            (5, 'gdn_d2d_bytes', 65_863_680), (6, 'cache_bytes', 1), (12, 'pending', 42),
            (0, 'capture_ns', 0), (6, 'restore_ns', 1), (7, 'first_ns', 500),
            (12, 'slots', 4096), (12, 'gpu_rows', 0), (8, 'wait_ns', 200),
        )
        for ordinal, field, value in mutations:
            with self.subTest(ordinal=ordinal, field=field):
                self.rows['B1'] = self.make_rows('B1')
                meta = self.rows['B1'][ordinal]['session']
                (meta if field in meta else meta['first'])[field] = value
                with self.assertRaises(ValueError):
                    self.check(grade=True)
        self.rows['B1'] = self.make_rows('B1')
        for row in self.rows['B1']:
            row['session']['elapsed_ns'] = 12 * 10**9
        with self.assertRaisesRegex(ValueError, 'exceed worker bound'):
            self.check('A1', 'B1')
        self.grader.assert_not_called()

    def test_locally_valid_retained_charge_must_agree_at_both_saves(self):
        for start, end in ((0, 6), (7, 13)):
            with self.subTest(start=start):
                self.rows['B1'] = self.make_rows('B1')
                for ordinal in range(start, end):
                    self.rows['B1'][ordinal]['session']['cache_bytes'] += 1
                with self.assertRaisesRegex(ValueError, 'charge differs from host control'):
                    self.check('A1', 'B1')

    def test_cross_arm_reply_drift_is_structured_without_private_payload(self):
        row = self.rows['B1'][11]
        row.update(ids=[99], text=self.reference.decode([99]))
        result = self.check('A1', 'B1')
        self.assertEqual(result['difference'], dict(left='A1', right='B1', control_request=11,
                                                    request=11, field='ids', position=0))
        for private in (_MARKER, 'synthetic-answer', '"text"', '"pending"', '"prompt_ids"'):
            self.assertNotIn(private, json.dumps(result))
        with self.assertRaises(ValueError):
            self.check(grade=True)
        self.grader.assert_not_called()

    def test_reference_pin_rejects_common_mode_stops_and_answers_on_first_arm(self):
        for changes in (dict(stop_id=248044), dict(ids=[97], text=self.reference.decode([97]))):
            with self.subTest(changes=changes):
                self.rows['A1'] = self.make_rows('A1')
                self.rows['A1'][12].update(changes)
                self.assertEqual(self.check('A1')['difference'],
                                 dict(left='reference', right='A1', field='output_digest'))
        self.grader.assert_not_called()

    def test_length_finish_and_alternate_reset_are_output_mismatches(self):
        row = self.rows['A1'][12]
        ids = row['ids'] * 512
        row.update(ids=ids, text=self.reference.decode(ids), completion_tokens=512,
                   finish_reason='length', stop_id=None)
        row['session'].update(committed=row['prompt_tokens'] + 511, pending=ids[-1])
        self.assertEqual(self.check('A1')['difference'],
                         dict(left='reference', right='A1', request=12, field='finish_reason'))
        self.rows['A1'] = self.make_rows('A1')
        self.rows['A1'][6].update(ids=[99], text=self.reference.decode([99]))
        self.assertEqual(self.check('A1')['difference'],
                         dict(left='reference', right='A1', request=6, field='repair_control'))
        self.grader.assert_not_called()

    def test_valid_but_different_work_is_rejected_for_each_repeat(self):
        for left, right, arms, field in (('A1', 'A2', _ORDER, 'cpu_rows'),
                                         ('B1', 'B2', _ORDER[:3], 'cpu_jobs')):
            with self.subTest(placement=left[0]):
                profile = self.rows[right][12]['session']['first']
                profile[field] += 1
                if field == 'cpu_rows':
                    profile['gpu_rows'] -= 1
                self.assertEqual(self.check(*arms)['difference'],
                                 dict(left=left, right=right, control_request=12, request=12,
                                      field='first.' + field))
                with self.assertRaises(ValueError):
                    self.check(grade=True)
                self.rows[right] = self.make_rows(right)
        self.grader.assert_not_called()

    def test_only_exact_complete_real_reference_grades_each_distinct_a1_repair(self):
        with self.assertRaises(ValueError):
            self.check('A1', 'B2')
        with self.assertRaises(ValueError):
            self.check('A1', 'B1', grade=True)
        with self.assertRaises(ValueError):
            self.check(grade=True, reference=Tokenizer())
        self.rows['A1'].pop()
        with self.assertRaises(ValueError):
            self.check('A1')
        self.rows['A1'] = self.make_rows('A1')
        self.diagnostic['specs']['A1']['requests'][0]['prompt_ids'][0] = 101
        with self.assertRaises(ValueError):
            self.check(grade=True)
        self.diagnostic['specs']['A1']['requests'][0]['prompt_ids'][0] = 100
        self.grader.assert_not_called()

        cases = [(i, case) for i, case in enumerate(repairs.CASES) if case is not None]
        self.grader.side_effect = [({}, dict(checks=2, primary=True, holdout=i != 12, verified=i != 12))
                                   for i, _ in cases]
        times = [t for i in range(12) for t in (100 * i, 101 * i + 1)]
        with patch.object(oracle, 'monotonic_ns', side_effect=times):
            verdict = self.check(grade=True)['coding']
        self.assertEqual(self.grader.call_args_list, [call(*case, self.rows['A1'][i]['text']) for i, case in cases])
        self.assertEqual([row['elapsed_ns'] for row in verdict], list(range(1, 13)))
        self.assertTrue(verdict[-1]['primary'])
        self.assertFalse(verdict[-1]['verified'])
        oracle.validate_grade(verdict)
        with self.assertRaises(ValueError):
            oracle.validate_grade(verdict[::-1])
        self.assertIsNone(self.check()['coding'])
        self.assertEqual(self.grader.call_count, 12)


if __name__ == '__main__':
    unittest.main()
