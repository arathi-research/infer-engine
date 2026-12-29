"""A restored outbound stop is neither an inbound warning nor a usable comparison."""
import json
import unittest

import deep256_arena_stop as stop
import deep256_campaign_guard as guard
from deep256_isolation import handoff
from deep256_panel import Invalid
from deep256_revision_phases import account
from test_deep256_revision_phases import owner, sample


class OutboundStop(unittest.TestCase):
    def test_exact_restored_stop_not_rejection_or_overrun(self):
        grant = dict(issue=138, track=guard.ARENA, seconds=900, at=10, boot='boot')
        start = dict(event='reserve', issue=138, track=guard.ARENA, boot='boot', at=20,
                     prev=guard.digest(grant), seconds=900, plan='snapshot')
        finish = dict(event='finish', issue=138, track=guard.ARENA, boot='boot', at=920,
                      elapsed=900, outcome='unsafe', restored=True, prev=guard.digest(start))
        stop._stop(start, finish, grant, start, 'snapshot')
        for change in (dict(outcome='completed'), dict(outcome='rejected'), dict(restored=False),
                       dict(prev='other'), dict(at=921, elapsed=901)):
            with self.subTest(change=change), self.assertRaises(Invalid):
                stop._stop(start, dict(finish, **change), grant, start, 'snapshot')
        with self.assertRaises(Invalid):
            stop._stop(start, finish, grant, start, 'other')

    def test_outbound_pages_are_never_valid_for_the_ordinary_reader(self):
        paging = handoff.paging
        base = dict(end_ns=100, pswpin=7, pswpout=9, oom_kill=0, boot='boot')
        summary = dict(baseline=base, last=dict(base, end_ns=100+3*paging.SECOND, pswpin=8, pswpout=11),
                       samples=3, max_elapsed_ns=paging.SECOND, page_size=4096, max_gap_ns=handoff.GAP,
                       policy_id=paging.POLICY_ID, policy_digest=paging.POLICY_DIGEST, violations=[],
                       warning=True, warning_intervals=2, swap_in_pages=1, swap_out_pages=2,
                       peak_window_bytes=12288, peak_interval_bytes=8192)
        for clean in (True, False):
            with self.assertRaises(RuntimeError):
                handoff._Host(summary, 'boot', 3., clean=clean)
        reader = stop._Outbound(summary, 'boot', 3.)
        reader.sample(dict(base, end_ns=101, pswpout=10))
        for change in (dict(pswpout=9), dict(pswpout=12), dict(pswpin=9), dict(oom_kill=1)):
            with self.subTest(change=change), self.assertRaises(Invalid):
                reader.sample(dict(dict(base, end_ns=102), **change))
        for change in (dict(swap_out_pages=1), dict(swap_out_pages=0), dict(peak_window_bytes=16384),
                       dict(last=dict(summary['last'], oom_kill=1))):
            with self.subTest(change=change), self.assertRaises(Invalid):
                stop._Outbound(dict(summary, **change), 'boot', 3.)

    def test_four_arm_startup_is_not_a_graded_worker_write(self):
        labels = ('A1', 'B1', 'B2', 'A2')
        owners = [owner(letter, i+50) for i, letter in enumerate('abcd')]
        receipts = [json.dumps(row).encode() for row in owners]
        phases = ['stock', 'drained', *(k+'-'+step for k in labels for step in ('ready', 'graded', 'released')), 'returned']
        lines = []
        for i, name in enumerate(phases):
            live = i in (0, len(phases)-1) or i % 3 != 1
            trial = owners[(i-2)//3] if live and 2 <= i < len(phases)-1 else None
            record = sample(0 if live else 1, trial)
            record.update(start_ns=100*(i+1), end_ns=100*(i+1)+4)
            if i >= 5:
                for key in ('before', 'after'):
                    record[key]['vmstat_pages'][1] += 11
                for key in ('/', '/system.slice'):
                    record['memory_stat_pages'][key][1] += 11
            lines.append(json.dumps(dict(at=i+1, phase=name, sample=record)))
        raw = ('\n'.join(lines)+'\n').encode()
        report = account(raw, receipts, labels)
        self.assertEqual(report['global_pages']['observed_pswpout_pages'], 11)
        self.assertEqual(report['live_worker']['observed_pswpout_pages'], 0)
        writes, = [g for g in report['gaps'] if g['pswpout_pages']]
        self.assertEqual((writes['phase'], writes['top_level_pages']['system']), ('startup', [0, 11]))
        for other in (receipts[:-1], [*receipts[:-1], receipts[0]]):
            with self.assertRaises(Invalid):
                account(raw, other, labels)
