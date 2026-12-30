"""Refuse substituted controls and other schedules on the long-context ticket."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import deep256_campaign_guard as guard
import native_long_plan as ticket
import native_long_result as evidence
import native_parity_result as parity
import native_session_plan as session


class LongGrant(unittest.TestCase):
    def test_only_the_second_candidate_can_have_the_historical_event(self):
        result = dict(plan_sha256=ticket.PARENT, proof_sha256=ticket.HANDOFF, prefix_sha256=ticket.tail.PREFIX_SHA,
                      interruption='rejected', outcome='return_review', restored=True, difference=None,
                      deployment=False, timing=False, host=dict(clean=False, observer_samples=127,
                          observer_warning=True, swap_in_pages=1, swap_out_pages=0, terminal_swap_in=1))
        records = [dict(arm=name, proof=dict(first=i*10, last=i*10+8))
                   for i, name in enumerate(('B1', 'B2', 'A2'))]
        event = dict(host=[1, 0], terminal=[1, 0], start_ns=11*10**9, end_ns=12*10**9)
        for change in (dict(start_ns=9*10**9), dict(end_ns=21*10**9), dict(terminal=[0, 0])):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'not isolated'):
                ticket._require_controls(result, records, [dict(event, **change)])
        for change in (dict(difference={'field': 'repeat.probe'}), dict(restored=False), dict(outcome='equal')):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'unrecognized'):
                ticket._require_controls(dict(result, **change), records, [event])

    def test_repriced_or_expanded_grant_rejected_even_with_fresh_bindings(self):
        with TemporaryDirectory() as d:
            run = Path(d)
            cfg = {'args': ['--pack', '/pack', '--native', '/native', '--ple-gguf', '/ple']}
            rows = [dict(op='reset') for _ in range(14)]
            def validate(**changes):
                plan = dict(schema=1, issue=224, track=ticket.TRACK, parent=ticket.PARENT, revision='rev',
                            run=str(run), at=100, boot='boot', seconds=5760, recovery=180, minimum_s=5540,
                            arm_s=5500, binary_sha256=ticket.BINARY_SHA, program='a'*64, cfg=cfg,
                            argv=session.smoke.worker_args(run, cfg), inputs={},
                            diagnostic=dict(requests={'A': rows}, specs={'A1': dict(requests=rows)}))
                plan.update(changes)
                plan['bindings'] = session._arm_bindings(plan)
                session._validate(plan, guard.digest(plan), 101, issue=224, track=ticket.TRACK,
                                  parent=ticket.PARENT, count=14)
                return plan
            self.assertEqual(list(validate()['bindings']), ['A1'])
            for change in (dict(arm_s=245), dict(seconds=5800), dict(minimum_s=1020), dict(recovery=120),
                           dict(diagnostic=dict(requests={'A': rows, 'B': rows}, specs={'A1': dict(requests=rows)}))):
                with self.subTest(fields=list(change)), self.assertRaises(RuntimeError):
                    validate(**change)
            with self.assertRaisesRegex(RuntimeError, 'inventory'):
                parity.trust(validate(), [dict(arm='A1', seals={}), dict(arm='A2', seals={})])
            with self.assertRaisesRegex(RuntimeError, 'only one'):
                ticket.command(run, {}, 'B1')

    def test_separate_continuation_failure_cannot_erase_a_good_retrieval(self):
        rows = [dict(correct=True, terminal=True, prompt_tokens=4, committed=1, reused=0) for _ in range(14)]
        for i, length in zip((0, 3, 6), ticket.inputs.TARGETS):
            rows[i]['prompt_tokens'] = length
        rows[7]['correct'] = False
        rows[5]['terminal'] = False
        summary = evidence._summary(dict(arms={'A1': dict(rows=rows, prefill_tokens=414247)}))
        self.assertEqual([x['retrieval'] for x in summary['lengths']], [True]*3)
        self.assertEqual([x['continuation'] for x in summary['lengths']], [True, True, False])
        self.assertEqual((summary['controls'], summary['incorrect'], summary['wrong_terminal']), (7, [7], [5]))


if __name__ == '__main__':
    unittest.main()
