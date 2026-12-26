import threading
import time
import unittest
from unittest.mock import patch

import deep256_campaign as c
import deep256_campaign_width as w
import deep256_campaign_guard as guard
from deep256_campaign_profile import Profile


class WidthTests(unittest.TestCase):
    def bundle(self, tokens, header, marks, question):
        return header + marks[0][1] + question

    def test_group_order_and_separate_tools(self):
        for n in (2, 4):
            waves = w.groups(n)
            self.assertEqual(len(waves), 24//n)
            self.assertTrue(all(len(x) == n for x in waves))
            self.assertNotEqual(next(i for i, x in enumerate(waves) if 'tool0' in x),
                                next(i for i, x in enumerate(waves) if 'tool1' in x))
            self.assertEqual([x for wave in waves for x in wave if x not in ('tool0', 'tool1')],
                             [t.name for t in c.tasks()])
        with self.assertRaises(w.p.Invalid):
            w.groups(3)

    def test_four_writers_and_holdout_cannot_borrow_recovery_time(self):
        duo = w._schedule(Profile.DUO)
        quad = w._schedule(Profile.QUAD)
        self.assertEqual(sum(quad['wave_checks']), 26)
        self.assertEqual(max(quad['wave_checks']), 5)
        self.assertGreater(quad['minimum_s'], guard.CAPS['quad']-guard.RESERVE)
        self.assertLess(duo['minimum_s'], guard.CAPS['duo']-guard.RESERVE)
        with self.assertRaisesRegex(w.p.Invalid, 'unsupported width profile'):
            w.prepare(None, 'solo', None)

    def test_four_requests_require_four_distinct_busy_slots_and_private_answers(self):
        slots = [dict(id=i, n_ctx=131072, is_processing=True) for i in range(4)]
        rows = [dict(content=key) for _, key in w._diagnostic_inputs(Profile.QUAD, self)]
        lives = [(1., 5.), (2., 6.), (2.5, 6.), (2.9, 4.)]
        evidence = rows, lives, (3., 3.5, slots)
        with patch.object(c, 'validate', return_value='render'), patch.object(w, '_parallel', return_value=evidence):
            def run():
                return w.diagnostic(Profile.QUAD, None, lambda: 10, None, None, self)
            self.assertEqual(run()['busy'], [0, 1, 2, 3])
            slots[3]['is_processing'] = False
            with self.assertRaisesRegex(w.p.Invalid, 'missing busy'):
                run()
            slots[3]['is_processing'] = True
            rows[3] = rows[1]
            with self.assertRaisesRegex(w.p.Invalid, 'cross-slot archive mismatch'):
                run()
            slots.pop()
            with self.assertRaisesRegex(RuntimeError, 'wrong active slot topology'):
                run()

    def test_three_way_intersection_cannot_prove_four_way_concurrency(self):
        slots = [dict(id=i, n_ctx=131072, is_processing=True) for i in range(4)]
        evidence = [], [(1., 2.), (1., 2.), (1., 2.), (2., 3.)], (1.1, 1.2, slots)
        with patch.object(w, '_parallel', return_value=evidence):
            with self.assertRaisesRegex(w.p.Invalid, 'outside concurrent'):
                w.diagnostic(Profile.QUAD, None, lambda: 10, None, None, self)

    def test_early_failure_aborts_other_connection(self):
        entered = threading.Event()
        cancelled = threading.Event()
        def chat(body):
            if body == 0:
                entered.set()
                self.assertTrue(cancelled.wait(3))
                return 'cancelled'
            self.assertTrue(entered.wait(3))
            raise RuntimeError('connect failed')
        with self.assertRaisesRegex(RuntimeError, 'connect failed'):
            w._parallel([0, 1], chat, cancelled.set)
        self.assertTrue(cancelled.is_set())

    def test_diagnostic_requires_busy_topology_overlap_and_own_answer(self):
        entered = threading.Barrier(3)
        release = threading.Event()
        def chat(body):
            import re
            start = time.monotonic()
            entered.wait(timeout=3)
            self.assertTrue(release.wait(3))
            return dict(content=re.search(r'\[([a-f0-9]+)\]', str(body)).group(1),
                        stream_lifetime=(start, time.monotonic()))
        def slots(*, wait_busy=False):
            self.assertTrue(wait_busy)
            entered.wait(timeout=3)
            start = time.monotonic()
            rows = [dict(id=i, n_ctx=131072, is_processing=True) for i in range(2)]
            end = time.monotonic()
            release.set()
            return start, end, rows
        with patch.object(c, 'validate', return_value='render'):
            emitted = []
            result = w.diagnostic(Profile.DUO, chat, lambda: 10, slots, release.set, self, emit=emitted.append)
        self.assertTrue(emitted[0]['inside'])
        self.assertEqual(emitted[0]['busy'], [0, 1])
        self.assertEqual(result['slots'], 2)
        self.assertGreater(result['overlap_s'], 0)

    def test_cross_talk_and_nonoverlapping_observation_reject(self):
        slots = [dict(id=i, n_ctx=131072, is_processing=True) for i in range(2)]
        rows = [dict(content='wrong'), dict(content='wrong')]
        with patch.object(c, 'validate', return_value='render'):
            with patch.object(w, '_parallel', return_value=(rows, [(1., 3.), (1., 3.)], (1.5, 2., slots))):
                with self.assertRaisesRegex(w.p.Invalid, 'cross-slot archive mismatch'):
                    w.diagnostic(Profile.DUO, None, lambda: 10, None, None, self)
            for interval in ((2., 3.), (1.9, 2.1), (.9, 1.1)):
                evidence = rows, [(1., 2.), (1., 2.)], (*interval, slots)
                with patch.object(w, '_parallel', return_value=evidence):
                    with self.assertRaisesRegex(w.p.Invalid, 'observation outside concurrent'):
                        w.diagnostic(Profile.DUO, None, lambda: 10, None, None, self)

    def test_bad_topology_or_observation_never_passes(self):
        row = dict(id=0, n_ctx=131072, is_processing=True)
        for rows in ([row, row], [row], [row, dict(id=1, n_ctx=262144, is_processing=True)]):
            with self.assertRaises(RuntimeError):
                Profile.DUO.slots(rows)

    def test_release_cutoff_bounds_serial_and_concurrent_sends(self):
        for parallel in (False, True):
            seen = []
            def chat(body, *, deadline):
                seen.append(deadline)
                return dict(stream_lifetime=(100., 101.))
            with (patch.object(c, 'warm'), patch.object(w, 'diagnostic'), patch.object(c, 'grade') as grader,
                  patch.object(w.time, 'monotonic', side_effect=[100., 100., 100., 100., 100., 181.])):
                with self.assertRaisesRegex(w.p.Invalid, 'stream consumed wave grading reserve'):
                    w.measure(Profile.DUO, parallel, chat, lambda: 200, None, None, lambda: None, self)
            self.assertEqual(seen, [180., 180.])
            grader.assert_not_called()

    def test_unscored_sibling_is_not_lost_when_first_stream_is_truncated(self):
        def chat(body, *, deadline):
            return dict(content='private output', reasoning='private thought', completion_tokens=768,
                        finish='length', stream_lifetime=(time.monotonic(), time.monotonic()))
        events = []
        with (patch.object(c, 'warm'), patch.object(w, 'diagnostic'), patch.object(c, 'grade') as grader,
              patch.object(c, 'validate', side_effect=w.p.Invalid('truncated')),
              self.assertRaisesRegex(w.p.Invalid, 'truncated')):
            w.measure(Profile.DUO, False, chat, lambda: 10000, events.append, None, None, None)
        grader.assert_not_called()
        self.assertEqual(events, [dict(name=name, event=event, completion_tokens=768, finish='length')
                                  for name, event in zip(w.groups(2)[0], ('invalid_output', 'ungraded_sibling'))])

    def test_serial_measure_grades_in_order_and_charges_tools(self):
        emitted = []
        def chat(body, *, deadline):
            return dict(content='answer', wall_s=.01, stream_lifetime=(time.monotonic(), time.monotonic()))
        def sample(name, body, row, render, queue_s=0):
            return dict(name=name, queue_s=queue_s)
        with (patch.object(c, 'warm'), patch.object(w, 'diagnostic', return_value=dict(passed=True)),
              patch.object(c, 'validate', return_value='digest'), patch.object(c, 'sample', side_effect=sample),
              patch.object(c, 'grade', return_value=dict(ok=True, verified=True, code='pass', holdout=None))):
            result = w.measure(Profile.DUO, False, chat, lambda: 10000, emitted.append, None, None, None)
        self.assertEqual([x['name'] for x in result['cases']], [t.name for t in c.tasks()])
        self.assertEqual([x['name'] for x in result['tools']], ['tool0', 'tool1'])
        self.assertEqual(len(emitted), 24)
        self.assertEqual(sum(wave['solved'] for wave in result['waves']), 22)
        self.assertTrue(all(wave['overlap_s'] == 0 for wave in result['waves']))

    def test_decision_rejects_reordered_waves_and_false_overlap(self):
        import copy
        names = [t.name for t in c.tasks()]
        def arm(parallel):
            cases = [dict(name=t.name, primary=True, holdout=True if c.checks(t) == 2 else None,
                          code='pass', verified=True, answer=t.name, service_s=.2) for t in c.tasks()]
            waves = [dict(names=g, elapsed_s=1., release_s=i, overlap_s=.1 if parallel else 0.,
                          streams=[[0, .5], [.4 if parallel else .5, .9]],
                          solved=sum(n in names for n in g)) for i, g in enumerate(w.groups(2))]
            def tool(name):
                return dict(name=name, prompt='p', request='r', answer='a', finish='tool_calls',
                            n=5, out=1, cached=0, thought=0)
            return dict(width=2, parallel=parallel, cases=cases, waves=waves,
                        tools=[tool('tool0'), tool('tool1')], wall_s=12.,
                        diagnostic=dict(passed=True, slots=2, busy=[0, 1], overlap_s=.1, observation_s=.05))
        arms = [arm(False), arm(True), arm(False)]
        with patch.object(c, 'compare', return_value=dict(passed=True, reasons=[])):
            self.assertTrue(w.decide(arms)['passed'])
            bad = copy.deepcopy(arms)
            bad[1]['waves'].reverse()
            with self.assertRaises(w.p.Invalid):
                w.decide(bad)
            bad = copy.deepcopy(arms)
            bad[1]['waves'][4]['overlap_s'] = 0
            with self.assertRaisesRegex(w.p.Invalid, 'inconsistent overlap'):
                w.decide(bad)
            bad[1]['waves'][4]['streams'][1][0] = .5
            self.assertIn('incomplete concurrent request overlap', w.decide(bad)['reasons'])
            bad = copy.deepcopy(arms)
            bad[1]['tools'][1]['answer'] = 'different'
            self.assertIn('tool negative control drift', w.decide(bad)['reasons'])
        drift = copy.deepcopy(arms)
        i = next(i for i, t in enumerate(c.tasks()) if c.checks(t) == 2)
        for arm in (drift[0], drift[2]):
            arm['cases'][i].update(verified=False, holdout=False, code='holdout')
            next(wave for wave in arm['waves'] if names[i] in wave['names'])['solved'] -= 1
        drift[2]['cases'][i].update(primary=False, code='mismatch')
        with patch.object(c, 'compare', return_value=dict(passed=True, quality=True, reasons=[])):
            result = w.decide(drift)
            self.assertIn('unstable control verdicts', result['reasons'])
            self.assertFalse(result['quality'] or result['passed'])
        drift[2]['cases'][i]['holdout'] = None
        with patch.object(c, 'compare', return_value=dict(passed=True, reasons=[])):
            with self.assertRaisesRegex(w.p.Invalid, 'inconsistent width verdict'):
                w.decide(drift)


if __name__ == '__main__':
    unittest.main()
