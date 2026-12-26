import copy
from threading import Event, Lock, current_thread, main_thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_overlap as overlap
from deep256_panel import Invalid, digest


class Clock:
    def __init__(self):
        self.ns = 0
        self.lock = Lock()

    def read(self):
        with self.lock:
            return self.ns

    def advance(self, seconds):
        with self.lock:
            self.ns += int(seconds*overlap.NS)


class Panel(unittest.TestCase):
    held = (3, 6, 10, 14)
    block_starts = (0, 4, 8, 12, 16, 20)

    def setUp(self):
        self.roster = [SimpleNamespace(name=f'job{i}', prompt=f'writer {i}') for i in range(22)]
        self.ids = {task.prompt: i for i, task in enumerate(self.roster)}
        holdouts = {self.roster[i].name: (i, True) for i in self.held}
        transfers = {task.name: SimpleNamespace(task=task, index=i)
                     for i, task in enumerate(self.roster) if i >= 16}
        c = overlap.c
        self.enterContext(patch.object(c, 'tasks', return_value=self.roster))
        self.enterContext(patch.object(c.audit, 'suites', return_value=(holdouts, transfers)))
        self.enterContext(patch.object(c.repairs, 'grade', side_effect=self.primary))
        self.enterContext(patch.object(c.audit, 'check', side_effect=self.independent))
        original = overlap._grade

        def mark_finished(task, text, stamp):
            try:
                return original(task, text, stamp)
            finally:
                self.finished[self.ids[task.prompt]].set()

        self.enterContext(patch.object(overlap, '_grade', side_effect=mark_finished))

    def measure(self, body):
        return digest(body), 5

    def primary(self, task, text, *, expanded):
        return self.checker(self.ids[task.prompt], False)

    def independent(self, fixture, text):
        if isinstance(fixture, tuple):
            return self.checker(*fixture)
        return self.checker(fixture.index, False)

    def checker(self, index, holdout):
        self.assertIsNot(current_thread(), main_thread())
        self.assertIsNone(self.active)
        self.active = index
        self.checked.append((index, holdout))
        try:
            if index in self.gated and not holdout:
                self.started[index].set()
                self.assertTrue(self.release[index].wait(2), 'test did not release its checker')
            else:
                self.clock.advance(.5 if index in self.held else 1)
            if self.late_grade == index:
                self.clock.advance(61)
            if self.fail_grade == index:
                raise TimeoutError('checker infrastructure')
            return dict(ok=not (holdout and index == 3), reason='private-checker-detail')
        finally:
            self.active = None

    def chat(self, body, *, check):
        self.assertIs(current_thread(), main_thread())
        self.assertIs(body['cache_prompt'], False)
        self.assertIs(body['strata_checkpoint'], False)
        check()
        message = body['messages'][0]['content']
        index = self.ids.get(message)
        if index is None:
            self.assertIsNone(self.active, 'tool or warmup while checker active')
            self.clock.advance(.5)
        else:
            self.sends.append(index)
            if index in self.block_starts and index:
                self.assertTrue(self.finished[index-1].is_set(), 'previous block not drained')
            if self.pipeline and index-1 in self.gated:
                self.assertTrue(self.started[index-1].wait(2), 'grader did not start')
                if self.timeout_send == index:
                    self.clock.advance(overlap.WRITER_S)
                    check()
                self.clock.advance(1)
                self.release[index-1].set()
                self.assertTrue(self.finished[index-1].wait(2), 'grader did not finish')
                self.clock.advance(1)
            else:
                self.clock.advance(overlap.WRITER_S if self.timeout_send == index else 2)
            if index == self.drop_budget_at:
                self.remaining = self.low_budget
        check()
        row = dict(model=overlap.Profile.SOLO.model, usage=dict(prompt_tokens=5, completion_tokens=2,
                   completion_tokens_details={'reasoning_tokens': 0}, total_tokens=7),
                   timings=dict(prompt_n=5, cache_n=0, predicted_n=2, draft_n=2, draft_n_accepted=1),
                   prompt_tokens=5, cached_tokens=0, completion_tokens=2, reasoning='',
                   content='OK' if index is None else f'private submission {index}', finish='stop',
                   call_id='', tool_name='', tool_args='', ttft_s=.1, visible_ttft_s=.15,
                   wall_s=.5 if index is None else 2)
        if body.get('tools'):
            row.update(content='', finish='tool_calls', call_id='private-id', tool_name='read_file',
                       tool_args='{"path":"policy.txt"}')
        return row

    def budget(self):
        self.assertIs(current_thread(), main_thread())
        if self.cancel_on_join and self.started[0].is_set():
            raise InterruptedError('owner cancelled while joining')
        return self.remaining

    def emit(self, row):
        self.assertIs(current_thread(), main_thread())
        self.receipts.append(row)

    def abort(self):
        self.abort_count += 1
        for event in self.release:
            event.set()

    def run_arm(self, *, pipeline=False, gated=(), late_grade=None, fail_grade=None, timeout_send=None,
                drop_budget_at=None, low_budget=0, cancel_on_join=False):
        self.pipeline, self.gated, self.late_grade = pipeline, gated, late_grade
        self.fail_grade, self.timeout_send = fail_grade, timeout_send
        self.drop_budget_at, self.low_budget, self.cancel_on_join = drop_budget_at, low_budget, cancel_on_join
        self.started, self.release, self.finished = ([Event() for _ in self.roster] for _ in range(3))
        self.remaining, self.active, self.abort_count = 300, None, 0
        self.sends, self.checked, self.receipts = [], [], []
        self.clock = Clock()
        with patch.object(overlap, 'monotonic_ns', self.clock.read):
            return overlap.measure(self.chat, self.budget, self.emit, None, self.abort,
                                   fixtures=self, overlap=pipeline)

    def bracket(self):
        return [self.run_arm(), self.run_arm(pipeline=True, gated=self.block_starts), self.run_arm()]

    def test_only_candidate_overlaps_and_exact_block_and_tool_costs(self):
        arms = self.bracket()
        result = overlap.decide(arms)
        self.assertTrue(result['passed'], result['reasons'])
        self.assertEqual([report['overlap_s'] for report in result['reports']], [0, 6, 0])
        self.assertAlmostEqual(result['ratio'], 66.5/60.5)
        self.assertGreater(result['ci95'][0], 1)
        self.assertEqual([arm['tool_s'] for arm in arms], [.5]*3)
        for arm, report in zip(arms, result['reports'], strict=True):
            for i in self.held:
                self.assertIs(arm['cases'][i]['holdout'], i != 3)
            self.assertEqual(arm['cases'][3]['code'], 'holdout')
            self.assertNotIn('job3', report['solved'])
        self.assertEqual([row['name'] for row in self.receipts], ['warm', *(t.name for t in self.roster), 'tool'])
        self.assertNotIn('private', str(self.receipts))

    def test_credit_requires_overlap_and_exact_signatures_and_verdicts(self):
        arms = self.bracket()
        self.assertIn('no measured grading overlap', overlap.decide([arms[0]]*3)['reasons'])
        for change in ({'answer': 'other'}, {'cached': 1}, {'native': dict(draft_n=3, draft_n_accepted=1)}):
            with self.subTest(change=change):
                bad = copy.deepcopy(arms)
                bad[1]['cases'][0].update(change)
                self.assertFalse(overlap.decide(bad)['passed'])
        bad = copy.deepcopy(arms)
        bad[1]['cases'][3].update(primary=False, holdout=False, code='mismatch')  # Solve set does not change.
        self.assertIn('changed verdicts or draft counts', overlap.decide(bad)['reasons'])
        bad = copy.deepcopy(arms)
        bad[1]['cases'][3].update(holdout=True, verified=True, code='pass')
        self.assertIn('changed verdicts or draft counts', overlap.decide(bad)['reasons'])

    def test_queue_savings_do_not_hide_slower_writers(self):
        arms = self.bracket()
        for case in arms[1]['cases']:
            case['reply_s'] += .1
        decision = overlap.decide(arms)
        self.assertIn('writer throughput regression before queueing', decision['reasons'])
        self.assertFalse(decision['passed'])

    def test_receipt_rejects_missing_holdout_and_unpaired_intervals(self):
        arms = self.bracket()
        for corrupt in (
                lambda arm: arm['cases'][3].update(holdout=None),
                lambda arm: arm['cases'].pop(),
                lambda arm: arm['cases'][1].update(send_ns=arm['cases'][0]['send_ns']),
                lambda arm: arm['cases'][1].update(grade_ns=arm['cases'][0]['grade_ns']),
                lambda arm: arm['block_ends_ns'].__setitem__(0, arm['block_ends_ns'][0]-1),
                lambda arm: arm['tool'].update(send_ns=arm['cases'][0]['send_ns']),
                lambda arm: arm.update(tool_s=arm['tool_s']*2)):
            bad = copy.deepcopy(arms)
            corrupt(bad[1])
            with self.assertRaises(Invalid):
                overlap.decide(bad)
        with self.assertRaises(Invalid):
            overlap.decide([arms[1], arms[1], arms[2]])

    def test_truncated_writer_is_recorded_without_grading_or_exposing_content(self):
        original = self.chat

        def truncate(body, *, check):
            row = original(body, check=check)
            if self.sends:
                row['finish'] = 'length'
            return row

        with patch.object(self, 'chat', truncate), self.assertRaisesRegex(Invalid, 'nonterminal'):
            self.run_arm(pipeline=True)
        self.assertEqual(self.checked, [])
        self.assertEqual(self.receipts[-1], dict(name='job0', event='invalid_output', finish='length',
                                                  prompt_tokens=5, completion_tokens=2, cached_tokens=0))

    def test_refuses_new_send_without_reserves_for_both_checks(self):
        # Index 3 needs primary+holdout; in the second block, index 6 has both pending.
        for prior in (2, 6):
            with self.subTest(prior=prior), self.assertRaisesRegex(Invalid, 'insufficient send and grading reserve'):
                self.run_arm(pipeline=True, gated=(prior,), drop_budget_at=prior,
                             low_budget=overlap.WRITER_S+3*overlap.CHECK_SECONDS)
            self.assertEqual(self.sends, list(range(prior+1)))
            self.assertEqual(self.abort_count, 1)
            self.assertIsNone(self.active)
            self.assertNotIn('tool', [row['name'] for row in self.receipts])

    def test_checker_timeout_propagates_and_stream_timeout_drains(self):
        with self.assertRaisesRegex(TimeoutError, 'checker infrastructure'):
            self.run_arm(pipeline=True, gated=(0,), fail_grade=0)
        self.assertTrue(self.finished[0].is_set())
        self.assertEqual([row['name'] for row in self.receipts], ['warm'])
        self.assertEqual(self.abort_count, 1)
        with self.assertRaisesRegex(Invalid, 'send exceeded its reserved time'):
            self.run_arm(pipeline=True, gated=(0,), timeout_send=1)
        self.assertIsNone(self.active)
        self.assertEqual(self.abort_count, 1)
        self.assertNotIn((1, False), self.checked)

    def test_late_grade_and_cancellation_drain_before_return(self):
        with self.assertRaisesRegex(Invalid, 'grade exceeded reserved time'):
            self.run_arm(late_grade=0)
        self.assertEqual([row['name'] for row in self.receipts], ['warm'])
        with self.assertRaisesRegex(InterruptedError, 'owner cancelled'):
            self.run_arm(gated=(0,), cancel_on_join=True)
        self.assertTrue(self.finished[0].is_set())
        self.assertIsNone(self.active)
        self.assertEqual(self.sends, [0])
        self.assertEqual(self.abort_count, 1)
