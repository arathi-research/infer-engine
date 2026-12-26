import copy
import json
import unittest

import deep256_campaign_effort as effort
from deep256_campaign_route import analyze
from deep256_panel import Invalid, digest


def _binding(label, cap=768, n=20):
    return dict(cap=cap, n=n, request=digest(['request', label]), prompt=digest(['render', label]))


def _sample(name, binding, *, out=10, low=False, tool=False):
    return dict(binding, name=name, answer=digest(['answer', name, low]), finish='tool_calls' if tool else 'stop',
                out=out, cached=0, thought=120 if low else 0,
                native=dict(prompt_n=binding['n'], cache_n=0, predicted_n=out, draft_n=9, draft_n_accepted=4),
                queue_s=0, ttft_s=.25, visible_ttft_s=None if tool else .5 if low else .25, reply_s=.75,
                at='ignored-journal-metadata')


def _verdict(primary, holdout=None, code='mismatch'):
    verified = primary and holdout is not False
    return dict(primary_ok=primary, holdout=holdout, verified=verified, verdict_s=1,
                code='pass' if verified else 'holdout' if primary else code)


def _change_out(row, value):
    row['out'] = row['native']['predicted_n'] = value


def _journal():
    """Synthetic sealed receipts, not an inference replay."""
    names = [f'task-{i}' for i in range(22)]
    feedback = dict(zip((0, 1, 2, 16), ('format', 'mismatch', 'syntax', 'neutral'), strict=True))
    entries, writers = [], []
    for i, name in enumerate(names):
        writer = _binding((name, 'writer'))
        retries = {reason: dict(visible=digest([name, reason]),
                                off=_binding((name, reason, 'off'), n=21),
                                low=_binding((name, reason, 'low'), n=19))
                   for reason in (effort.FEEDBACK if i < 16 else ('neutral',))}
        holdout = True if i == 0 else False if i == 3 else None
        entries.append(dict(name=name, checks=1 + (holdout is not None), writer=writer, retries=retries))
        row = _sample(name, writer)
        reason = feedback.get(i)
        row.update(event='writer', feedback=reason, **_verdict(reason is None, holdout,
                   'mismatch' if reason == 'neutral' else reason))
        writers.append(row)
    warm = _sample('warm', _binding('warm', cap=32))
    del warm['cap']
    warm['request'] = digest(effort.c.off('Reply with exactly OK.', 32))
    sealed = effort._seal('writer1', writers)
    tool = _binding('tool', cap=192)
    rows = [warm, *writers, dict(sealed, at=0), dict(_sample('tool', tool, tool=True), event='tool', seconds=1)]
    sweeps = {
        'A1': [(40, True), (30, False), (50, False), (60, False)],
        'B': [(200, True), (200, True), (200, False), (200, True)],
        'A2': [(45, True), (30, True), (50, False)],
    }
    for label, outcomes in sweeps.items():
        low = label == 'B'
        for (i, reason), (out, passed) in zip(feedback.items(), outcomes):
            name = names[i]
            variant = entries[i]['retries'][reason]
            retry = _sample(name, variant['low' if low else 'off'], out=out, low=low)
            if label == 'A2' and i < 2:
                retry['answer'] = digest(['changed', name])
            retry.update(event='retry', policy=label, parent=writers[i]['answer'], feedback=reason,
                         visible=variant['visible'], roster=sealed['seal'], **_verdict(passed, True if i == 0 else None))
            rows.append(retry)
    return rows, dict(task_ids=names, entries=entries, tool=tool)


class Route(unittest.TestCase):
    def setUp(self):
        self.rows, self.spec = _journal()

    def test_selected_low_is_observed_even_when_its_off_control_is_missing(self):
        result = analyze(self.rows, self.spec)
        self.assertEqual(result['opportunities'], {'low': ['task-1', 'task-16'], 'off': ['task-0', 'task-2']})
        self.assertNotIn('task-3', result['first_pass'])  # Primary pass, failed independent holdout.
        self.assertEqual(len(result['first_pass']), 17)
        self.assertEqual(result['all_low']['observed_retry_output_tokens'], 800)
        self.assertEqual(result['all_low']['retry_thought_tokens'], 480)
        self.assertEqual(result['all_low']['recovered'], ['task-0', 'task-1', 'task-16'])
        self.assertEqual(result['all_off']['A1']['losses_vs_low']['certain'], ['task-1', 'task-16'])
        off = result['all_off']['A2']
        self.assertEqual(off['unknown'], ['task-16'])
        self.assertEqual(off['retry_output_tokens'], {'min': 126, 'max': 893})
        self.assertEqual(off['output_tokens_saved_vs_low'], {'min': -93, 'max': 674})
        self.assertEqual(off['verified_delta_vs_low'], {'min': -1, 'max': 0})
        self.assertEqual(off['losses_vs_low'], {'certain': [], 'possible': ['task-16']})
        self.assertIsNone(off['verdict_service_seconds'])
        routed = result['routed']['A2']
        self.assertEqual(routed['retry_output_tokens'], {'min': 495, 'max': 495})
        self.assertEqual(routed['recovered'], result['all_low']['recovered'])
        self.assertIn('task-16', routed['solved'])
        self.assertEqual(routed['verdict_service_seconds'], 4)
        self.assertEqual(result['a2_prefix'], dict(observed=['task-0', 'task-1', 'task-2'], missing=['task-16'],
                         first_missing='task-16', answer=['task-0', 'task-1'], verdict=['task-1'], counts=['task-0']))
        self.assertTrue(result['screen'])
        aggregate = json.dumps(result, allow_nan=False)
        self.assertNotIn(self.rows[1]['answer'], aggregate)
        self.assertNotIn(self.rows[1]['at'], aggregate)

    def test_missing_selected_off_stays_unknown_even_if_screen_would_otherwise_pass(self):
        del self.rows[-1]
        for row in self.rows[29:33]:
            _change_out(row, 700)
        result = analyze(self.rows, self.spec)
        routed = result['routed']['A2']
        self.assertEqual(routed['unknown'], ['task-2'])
        self.assertEqual(routed['retry_output_tokens'], {'min': 1446, 'max': 2213})
        self.assertEqual(routed['verified_recoveries'], {'min': 3, 'max': 4})
        self.assertEqual(routed['gains_vs_low'], {'certain': [], 'possible': ['task-2']})
        self.assertEqual(routed['losses_vs_low']['possible'], [])
        self.assertIsNone(routed['verdict_service_seconds'])
        self.assertFalse(result['screen'])
        self.rows[31].update(_verdict(True))  # Now the missing off substitution could lose a low solve.
        result = analyze(self.rows, self.spec)
        self.assertEqual(result['routed']['A2']['losses_vs_low'], {'certain': [], 'possible': ['task-2']})

    def test_exact_savings_threshold_and_solve_loss(self):
        _change_out(self.rows[33], 160)
        _change_out(self.rows[35], 160)
        self.assertTrue(analyze(self.rows, self.spec)['screen'])
        _change_out(self.rows[35], 161)
        self.assertFalse(analyze(self.rows, self.spec)['screen'])
        _change_out(self.rows[35], 100)
        self.rows[33].update(_verdict(False, True))
        self.rows[35].update(_verdict(True))
        result = analyze(self.rows, self.spec)
        self.assertFalse(result['screen'])
        self.assertEqual(result['routed']['A2']['verified_delta_vs_low'], {'min': 0, 'max': 0})
        self.assertEqual(result['routed']['A2']['losses_vs_low']['certain'], ['task-0'])
        self.assertEqual(result['routed']['A2']['gains_vs_low']['certain'], ['task-2'])

    def test_rejects_drop_repeat_reorder_and_terminal_rows(self):
        extra = dict(self.rows[-1], event='retry_unavailable')
        for rows in (self.rows[:32], self.rows[:33], self.rows + [extra], self.rows + [self.rows[-1]],
                     self.rows[:2] + [self.rows[1]] + self.rows[3:], self.rows[:27] + self.rows[28:],
                     self.rows[:25] + self.rows[26:27] + self.rows[25:26] + self.rows[27:]):
            with self.subTest(length=len(rows)), self.assertRaises(Invalid):
                analyze(rows, self.spec)
        # A complete A2 is not the frozen interruption either.
        final = dict(self.rows[28], policy='A2')
        with self.assertRaises(Invalid):
            analyze(self.rows + [final], self.spec)

    def test_rejects_leakage_and_unbound_render_or_lineage(self):
        for i, change in [(0, {'request': digest('foreign warm')}), (0, {'thought': 1}),
                          (1, {'content': 'leak'}), (24, {'finish': 'stop'}), (24, {'seconds': .5}),
                          (25, {'thought': 1}), (26, {'request': digest('other request')}),
                          (27, {'prompt': digest('other render')}), (28, {'visible': digest('other message')}),
                          (29, {'thought': 0}), (30, {'parent': digest('other writer')}),
                          (31, {'roster': digest('other roster')}), (33, {'policy': 'A1'}),
                          (34, {'answer': 'not a digest'})]:
            with self.subTest(index=i, field=next(iter(change))), self.assertRaises(Invalid):
                rows = copy.deepcopy(self.rows)
                rows[i].update(change)
                analyze(rows, self.spec)

    def test_rejects_inconsistent_verdicts_holdouts_and_feedback(self):
        for i, change in [(1, {'holdout': None}), (2, {'feedback': 'format'}), (4, {'feedback': 'mismatch'}),
                          (4, {'verified': True, 'code': 'pass'}), (5, {'holdout': True}),
                          (17, {'feedback': 'mismatch'}), (25, {'verified': False}),
                          (26, {'code': 'holdout'}), (29, {'holdout': False}), (30, {'primary_ok': 1})]:
            with self.subTest(index=i, field=next(iter(change))), self.assertRaises(Invalid):
                rows = copy.deepcopy(self.rows)
                rows[i].update(change)
                analyze(rows, self.spec)

    def test_rejects_invalid_counts_cache_and_timing(self):
        for i, key, value in [(0, 'reply_s', float('nan')), (1, 'queue_s', .125), (24, 'out', 193),
                              (25, 'verdict_s', .5), (28, 'visible_ttft_s', .5), (29, 'n', 21),
                              (29, 'out', 769), (30, 'cached', 1), (35, 'verdict_s', 10**400)]:
            with self.subTest(index=i, field=key), self.assertRaises(Invalid):
                rows = copy.deepcopy(self.rows)
                rows[i][key] = value
                if key == 'out':
                    rows[i]['native']['predicted_n'] = value
                if key == 'cached':
                    rows[i]['native'].update(cache_n=value, prompt_n=rows[i]['n']-value)
                analyze(rows, self.spec)
        self.rows[29]['native']['draft_n_accepted'] = 10
        with self.assertRaises(Invalid):
            analyze(self.rows, self.spec)
        del self.rows[29]['native']['draft_n']
        with self.assertRaises(Invalid):
            analyze(self.rows, self.spec)


if __name__ == '__main__':
    unittest.main()
