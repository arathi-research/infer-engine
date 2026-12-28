"""Synthetic protocol faults only. These fixtures are never benchmark evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import deep256_campaign_scale as campaign
from deep256_panel import Invalid
import deep256_scale_events as events
from test_deep256_scale_study import fixture


def frame(row):
    return (json.dumps(row, separators=(',', ':'))+'\n').encode()


def samples():
    host = dict(schema=1, t=6, k=2048, poisons=[90, 165], parity=True,
                shapes=[dict(n=n, output_cells=6*n, partial_cells=24*n, input_digest='inputs',
                             output_digest='outputs', partial_digest='scratch') for n in (512, 8192)])
    ref, proof = fixture(host)
    results = []
    for witness, copies, size in zip(proof['shapes'], (8, 1), (8912896, 17825792), strict=True):
        rows = []
        for j in range(12):
            cycle = [[j, 'stock', 'split', 100, 92, 101], [j, 'stock', 'aligned', 100, 84, 101],
                     [j, 'split', 'aligned', 92, 84, 92]]
            rows.extend(cycle[j%3:]+cycle[:j%3])
        results.append(dict(n=witness['n'], copies=copies, weights_bytes=size,
                            samples=rows, checks=[witness.copy() for _ in range(copies-1)]))
    timing = dict(warmups=32, launches=128, triplets=12, shapes=results)
    return ref, frame(proof), dict(parity=proof, timing=timing)


class Scoring(unittest.TestCase):
    def test_graph_units_and_incremental_gate(self):
        ref, baseline, row = samples()
        report = events.score(baseline, frame(row), ref)
        self.assertEqual(report['selection'], 'aligned')
        self.assertEqual(report['comparisons']['512']['aligned_vs_stock']['median_us'], [100, 84, 101])
        self.assertEqual(report['comparisons']['512']['aligned_vs_split']['wins'], 12)
        for sample in row['timing']['shapes'][0]['samples']:
            if sample[1] == 'split':
                sample[4] = 90
        self.assertEqual(events.score(baseline, frame(row), ref)['selection'], 'split')

    def test_stopped_diagnostic_never_scores_even_a_clear_winner(self):
        ref, baseline, row = samples()
        with patch.object(events.matrix, 'bracket', side_effect=AssertionError('scored stopped timings')):
            self.assertEqual(events.diagnostics(baseline, frame(row), ref), dict(
                parity=True, timing_admissible=False,
                shapes=[dict(n=n, copies=c, triplets=36, graph_calls=13824) for n, c in ((512, 8), (8192, 1))]))
            row['timing']['shapes'][1]['samples'].pop()
            with self.assertRaisesRegex(Invalid, 'incomplete rotation'):
                events.diagnostics(baseline, frame(row), ref)

    def test_secondary_loss_control_drift_and_uncertainty_veto(self):
        ref, baseline, row = samples()
        primary, secondary = row['timing']['shapes']
        for sample in secondary['samples']:
            if sample[1:3] == ['stock', 'aligned']:
                sample[4] = 104
        for sample in primary['samples']:
            if sample[1:3] == ['stock', 'split']:
                sample[5] = 115
            if sample[1:3] == ['split', 'aligned'] and sample[0] < 5:
                sample[4] = 106
        result = events.score(baseline, frame(row), ref)
        self.assertEqual(result['selection'], 'stock')
        self.assertFalse(any(result['passed'].values()))
        self.assertLess(result['comparisons']['512']['aligned_vs_split']['paired_ci95'][0], 1)

    def test_extra_witness_missing_copy_and_incomplete_schedule(self):
        for corrupt in (lambda s: s['checks'].pop(), lambda s: s['checks'][1].update(output_digest='different'),
                        lambda s: s.update(weights_bytes=1114112), lambda s: s.update(copies=True),
                        lambda s: s['samples'].pop(), lambda s: s['samples'].reverse(),
                        lambda s: s['samples'][0].__setitem__(0, False),
                        lambda s: s['samples'][3].__setitem__(3, 0),
                        lambda s: s['samples'][4].__setitem__(4, float('nan')),
                        lambda s: s['samples'][3].__setitem__(3, 1e6)):
            ref, baseline, row = samples()
            corrupt(row['timing']['shapes'][0])
            with self.assertRaises((Invalid, ValueError)):
                events.score(baseline, frame(row), ref)
        ref, baseline, row = samples()
        for raw in (frame(dict(row, timing=None)), frame(row)*2, frame(row)[:-1]):
            with self.assertRaises(Invalid):
                events.score(baseline, raw, ref)
        row['parity']['shapes'][1]['arms']['aligned']['guard_failures'] = 1
        with self.assertRaises(Invalid):
            events.score(baseline, frame(row), ref)

    def test_bad_parity_or_unexpected_stderr_never_launches_events(self):
        ref, baseline, row = samples()
        bad = frame(dict(row['parity'], parity=False, reason='bit-parity'))
        for raw, log in ((bad, campaign.BANNER), (baseline, campaign.BANNER+b'warning\n')):
            with TemporaryDirectory() as d:
                window = SimpleNamespace(work=Path(d), plan={'arm_s': 65}, budget=lambda seconds: None)
                def probe(win, name, validate):
                    self.assertEqual(name, 'parity')
                    (win.work/name).mkdir()
                    (win.work/name/'device.log').write_bytes(log)
                    return raw
                with self.assertRaises(Invalid):
                    campaign.compare(window, None, probe, ref)
                self.assertEqual((window.work/'parity.jsonl').read_bytes(), raw)
                self.assertFalse((window.work/'events.jsonl').exists())


class Ticket(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run = Path(directory.name)
        self.grant = dict(issue=84, boot='new', at=200, run=str(self.run))
        clock = patch.object(guard, 'clock', return_value=210)
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def test_single_issue_no_old_tracks_no_legacy_launch(self):
        old = guard.Ledger(self.run/'legacy', 'new', [guard.initial('new', 100)])
        with self.assertRaises(RuntimeError):
            old.reserve(84, 'scale-bench', 'a'*64)
        with self.assertRaises(Invalid):
            campaign.Ticket(self.run, 'new', dict(self.grant, issue=80))
        with self.assertRaises(Invalid):
            campaign.Ticket(self.run, 'old', self.grant)
        ledger = campaign.Ticket(self.run, 'new', self.grant)
        for issue, track in ((53, 'scale-bench'), (80, 'scale-bench'), (84, 'dense-mma')):
            with self.assertRaises(Invalid):
                ledger.reserve(issue, track, 'a'*64)
        start = ledger.reserve(84, 'scale-bench', 'a'*64)
        self.assertEqual(start['seconds'], 420)
        self.assertEqual(start['prev'], guard.digest(self.grant))
        self.clock.return_value += 55
        ledger.finish(True, 'completed')
        with self.assertRaises(RuntimeError):
            ledger.reserve(84, 'scale-bench', 'a'*64)
        ledger.path.unlink()
        with self.assertRaises(Invalid):
            campaign.Ticket(self.run, 'new', self.grant)

    def test_gpu_timing_requires_collectors_to_be_out_for_the_entire_reservation(self):
        from deep256_campaign_handoff import _Evidence
        from test_deep256_isolation import collectors

        folder = self.run/'comparison'
        folder.mkdir()
        campaign.shapes.write(folder/'router-closed.json', frame(dict(at=123456)))
        for start, end in ((201, 230), (199, 224)):
            path = folder/'pollers.json'
            campaign.shapes.write(path, frame(dict(start=start, end=end, before=collectors(1), after=collectors(3))))
            with self.assertRaisesRegex(Invalid, 'uncovered benchmark interval'):
                campaign._coverage(_Evidence(self.run), dict(at=200), dict(at=225))
            path.unlink()

    def test_ticket_rejects_unsafe_return_and_unfinished_runs(self):
        ledger = campaign.Ticket(self.run, 'new', self.grant)
        ledger.reserve(84, 'scale-bench', 'b'*64)
        with self.assertRaises(Invalid):
            campaign.Ticket(self.run, 'new', self.grant)
        self.clock.return_value += 421
        with self.assertRaisesRegex(RuntimeError, 'overrun'):
            ledger.finish(True, 'completed')
        self.assertEqual(len(ledger.path.read_text().splitlines()), 2)
