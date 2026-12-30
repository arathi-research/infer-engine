"""Portable checks of prompt-only attribution and the closed legacy proof."""

from copy import deepcopy
import json
import unittest
from unittest.mock import call, patch

import deep256_campaign_guard as guard
import native_coding
import native_first_oracle as oracle
import native_gdn_oracle as gdn


_ORDER = ('A1', 'B1', 'B2', 'A2')
_STARTS = (0, 4, 8)
_HITS = (1, 2, 5, 6, 9, 10, 12)
_RESETS = (3, 7)
_MARKER = 'abcdef123456'


class Tokenizer:
    def decode(self, ids):
        return ''.join({10: 'The sum is 42', 11: _MARKER}.get(i, f'private-repair-{i}') for i in ids)


class FirstOracle(unittest.TestCase):
    def setUp(self):
        self.reference = object.__new__(native_coding.Reference)
        self.reference._tokenizer = Tokenizer()
        requests = [dict(op='reset' if i in _RESETS else 'save' if i in _STARTS else 'reuse',
                         cut=0 if i in _RESETS else (8, 384, 1240)[min(i // 4, 2)]) for i in range(13)]
        prompts = (1265, 1267, 1273, 9) * 2 + (1265, 1267, 1273, 1273, 1273)
        self.diagnostic = dict(
            marker=_MARKER,
            requests={arm: deepcopy(requests) for arm in ('A', 'B')},
            specs={arm: dict(requests=[dict(prompt_ids=[100] * n, max_tokens=24)
                                       for n in prompts]) for arm in _ORDER})
        frozen = deepcopy(self.diagnostic)

        def check_plan(diag, _reference):
            if diag != frozen:
                raise ValueError('first-prediction plan drift')

        self.check_plan = check_plan
        self.enterContext(patch.object(oracle.inputs, 'check_plan', side_effect=check_plan))
        self.rows = {arm: self.make_rows(arm) for arm in _ORDER}
        output = [dict({key: value for key, value in row.items() if key != 'session'},
                       committed=row['session']['committed'], pending=row['session']['pending'])
                  for row in self.rows['A1']]
        self.enterContext(patch.object(gdn, '_OUTPUT_SHA', guard.digest(output)))
        self.grader = self.enterContext(patch.object(
            native_coding, '_grade_submission',
            return_value=({}, dict(checks=2, primary=True, holdout=True, verified=True))))

    def make_rows(self, arm):
        rows = []
        for i, (request, spec) in enumerate(zip(self.diagnostic['requests'][arm[0]],
                                                self.diagnostic['specs'][arm]['requests'], strict=True)):
            reset, save, hit = i in _RESETS, i in _STARTS, i in _HITS
            cut, prompt = request['cut'], len(spec['prompt_ids'])
            reused = cut if hit else 0
            # All locked cuts are width-eight aligned. Include width-one and
            # width-three tails and a reset with just two verifier windows.
            width = (prompt - reused) % 8
            widths = [0] * 8
            widths[7] = (prompt - reused) // 8
            if width:
                widths[width - 1] = 1
            windows = sum(widths)
            jobs = 0 if reset else i + (2 if arm[0] == 'A' else 1)
            timer = 4 + _ORDER.index(arm)
            first = dict(slots=4096 if arm[0] == 'A' else 8192, widths=widths, windows=windows,
                         calls=40 * windows, cpu_jobs=jobs, cpu_rows=2 * jobs,
                         gpu_rows=320 * (prompt - reused) - 2 * jobs, run_ns=3 * timer,
                         doorbell_ns=timer, dispatch_ns=timer, commit_ns=timer,
                         wait_ns=timer, wait_calls=1 if reset else 2, reset_ns=timer)
            ids = [10 if reset else 32 if i >= 11 else 30 + i % 4]
            image = 66_168_872 + 9_440 * cut
            meta = dict(op=request['op'], committed=prompt + 1, pending=None, first=first,
                        reused=reused, captured_bytes=image if save else 0,
                        restored_bytes=2 * image if hit else 0,
                        cache_bytes=0 if reset else image + 20_000 + 4 * cut,
                        first_ns=100 + i, elapsed_ns=200 + i, gdn_mode='host',
                        capture_ns=timer if save else 0, restore_ns=timer if hit or i == 11 else 0,
                        gdn_device_bytes=0, gdn_d2d_bytes=0, gdn_status_bytes=0)
            rows.append(dict(ids=ids, text=self.reference.decode(ids), prompt_tokens=prompt, completion_tokens=1,
                             finish_reason='stop', stop_id=248046, session=meta))
        return rows

    def bundles(self, arms):
        return {arm: {'output': ''.join(json.dumps(row) + '\n' for row in self.rows[arm]).encode()}
                for arm in arms}

    def check(self, *arms, grade=False):
        return oracle.check(self.diagnostic, self.bundles(arms or _ORDER), self.reference, grade=grade)

    def test_exact_host_panel_accepts_different_placement_work_and_repeat_times(self):
        result = self.check()
        self.assertIsNone(result['difference'])
        self.assertIsNone(result['coding'])
        metrics = result['metrics']['arms']
        a, b = metrics['A1']['rows'], metrics['B1']['rows']
        self.assertEqual([a[i]['first']['windows'] for i in (0, 3, 8, 10, 11, 12)],
                         [159, 2, 159, 5, 160, 5])
        self.assertEqual(a[1]['first']['widths'], [0, 0, 1, 0, 0, 0, 0, 157])
        self.assertEqual(a[11]['cache_bytes'], a[10]['cache_bytes'])
        self.assertEqual([a[i]['reused'] for i in (10, 11, 12)], [1240, 0, 1240])
        self.assertEqual(a[3]['first']['cpu_rows'], 0)
        self.assertLess(b[0]['first']['cpu_jobs'], a[0]['first']['cpu_jobs'])
        self.assertNotEqual(a[0]['first']['run_ns'], metrics['A2']['rows'][0]['first']['run_ns'])
        self.assertEqual(metrics['B1']['elapsed_ns'], sum(200 + i for i in range(13)))
        self.grader.assert_not_called()

    def test_profile_schema_and_altered_work_are_rejected(self):
        meta = self.rows['B1'][1]['session']
        original = meta['first']
        for changes in (dict(slots=4096), dict(windows=157), dict(calls=6319),
                        dict(widths=[0, 1, 0, 0, 0, 0, 0, 157]),
                        dict(widths=[0, 0, True, 0, 0, 0, 0, 157]),
                        dict(widths=original['widths'][:-1]), dict(cpu_rows=1),
                        dict(cpu_jobs=0), dict(cpu_jobs=-1), dict(gpu_rows=2**64),
                        dict(gpu_rows=original['gpu_rows'] + 1), dict(run_ns=12.0),
                        dict(wait_calls=True), dict(unknown=0)):
            with self.subTest(changes=changes):
                meta['first'] = dict(original, **changes)
                with self.assertRaises(ValueError):
                    self.check('A1', 'B1')
        meta['first'] = dict(original)
        del meta['first']['dispatch_ns']
        with self.assertRaises(ValueError):
            self.check('A1', 'B1')
        self.grader.assert_not_called()

    def test_job_bound_accounts_for_the_partial_width(self):
        first = self.rows['A1'][3]['session']['first']
        # One width-eight window can give 320 jobs eight rows each. The
        # next job can cover one row in the tail, not two.
        first.update(cpu_jobs=321, cpu_rows=2561, gpu_rows=319)
        self.assertIsNone(self.check('A1')['difference'])
        first.update(cpu_rows=2562, gpu_rows=318)
        with self.assertRaisesRegex(ValueError, 'routing accounting'):
            self.check('A1')

    def test_nested_and_disjoint_time_budgets_include_checkpoint(self):
        for i, checkpoint in ((0, 'capture_ns'), (1, 'restore_ns'), (11, 'restore_ns')):
            meta = self.rows['A1'][i]['session']
            first = meta['first']
            first['run_ns'] = first['dispatch_ns'] + first['doorbell_ns']
            first['wait_ns'] = (meta['first_ns'] - meta[checkpoint] - first['run_ns'] -
                                first['commit_ns'] - first['reset_ns'])
            with self.subTest(ordinal=i):
                self.assertIsNone(self.check('A1')['difference'])
                first['doorbell_ns'] += 1
                with self.assertRaisesRegex(ValueError, 'duration accounting'):
                    self.check('A1')
                first['doorbell_ns'] -= 1
                first['wait_ns'] += 1
                with self.assertRaisesRegex(ValueError, 'duration accounting'):
                    self.check('A1')
                first['wait_ns'] -= 1
        self.rows['A1'][3]['session']['first']['wait_calls'] = 2
        with self.assertRaisesRegex(ValueError, 'wait or duration'):
            self.check('A1')
        self.grader.assert_not_called()

    def test_same_history_work_drift_is_reported_in_both_placements(self):
        for left, right, arms in (('A1', 'A2', _ORDER), ('B1', 'B2', _ORDER[:3])):
            with self.subTest(placement=left[0]):
                first = self.rows[right][12]['session']['first']
                first['cpu_jobs'] += 1
                result = self.check(*arms)
                self.assertEqual(result['difference'], dict(left=left, right=right,
                                     control_request=12, request=12, field='first.cpu_jobs'))
                self.assertIsNone(result['coding'])
                with self.assertRaises(ValueError):
                    self.check(grade=True)
                first['cpu_jobs'] -= 1
        self.grader.assert_not_called()

    def test_host_checkpoint_in_b_and_legacy_schema_stays_closed(self):
        meta = self.rows['B1'][1]['session']
        for key, value in (('gdn_mode', 'device'), ('gdn_device_bytes', 65_994_756),
                           ('gdn_d2d_bytes', 65_863_680), ('restored_bytes', 0)):
            original = meta[key]
            meta[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check('A1', 'B1')
            meta[key] = original
        with patch.object(gdn.inputs, 'check_plan', side_effect=self.check_plan):
            with self.assertRaisesRegex(ValueError, 'unexpected object fields'):
                gdn.check(self.diagnostic, self.bundles(('A1',)), self.reference)
        del self.rows['A1'][0]['session']['first']
        with self.assertRaisesRegex(ValueError, 'unexpected object fields'):
            self.check('A1')
        self.grader.assert_not_called()

    def test_mismatch_and_errors_do_not_expose_private_output(self):
        self.rows['B1'][1].update(ids=[91], text=self.reference.decode([91]))
        result = self.check('A1', 'B1')
        self.assertEqual(result['difference'], dict(left='A1', right='B1', control_request=1,
                             request=1, field='ids', position=0))
        serialized = json.dumps(result)
        for private in (_MARKER, 'private-repair', '"text"', '"prompt_ids"', '"pending"'):
            self.assertNotIn(private, serialized)
        self.assertNotIn('"ids"', json.dumps(result['metrics']))
        self.rows['B1'][1].update(ids=[11], text=_MARKER)
        with self.assertRaisesRegex(ValueError, r'^private marker present in payback output$'):
            self.check('A1', 'B1')
        self.grader.assert_not_called()

    def test_common_mode_answer_drift_fails_the_pinned_digest(self):
        for rows in self.rows.values():
            for i in (0, 4, 8):
                rows[i].update(ids=[91], text=self.reference.decode([91]))
        self.assertEqual(self.check()['difference'], dict(left='reference', right='A1', field='output_digest'))
        with self.assertRaises(ValueError):
            self.check(grade=True)
        self.grader.assert_not_called()

    def test_only_complete_exact_panel_can_grade_three_distinct_a1_repairs(self):
        with self.assertRaises(ValueError):
            self.check('A1', 'B1', grade=True)
        with self.assertRaises(ValueError):
            self.check('A1', 'B2')
        with self.assertRaises(ValueError):
            oracle.check(self.diagnostic, self.bundles(_ORDER), Tokenizer(), grade=True)
        self.grader.assert_not_called()
        with patch.object(oracle, 'monotonic_ns', side_effect=(1, 3, 4, 7, 9, 13)):
            result = self.check(grade=True)
        self.assertEqual(self.grader.call_args_list,
                         [call(*case, self.rows['A1'][i]['text']) for i, case in enumerate(oracle.inputs.CASES)])
        self.assertEqual([grade['elapsed_ns'] for grade in result['coding']], [2, 3, 4])
        with self.assertRaises(ValueError):
            oracle.validate_grade(list(reversed(result['coding'])))


if __name__ == '__main__':
    unittest.main()
