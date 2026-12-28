"""Synthetic boundary cases. None of these frames constitutes a device result."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import deep256_campaign_scale as campaign
from deep256_panel import Invalid
import deep256_stream_score as study
from test_deep256_bandwidth import arm
from test_deep256_scale_events import frame


def sample():
    host = []
    proof = dict(schema=1, k=2048, t=6, poisons=[90, 165], parity=True, reason=None,
                 device=dict(major=8, minor=6, sm_count=82), shapes=[])
    symbols = dict(stock='example_t6', cta128='deep256_q8_cta128', cta256='deep256_q8_cta256')
    ref = dict(host=dict(shapes=host), linked={k: dict(symbol=v) for k, v in symbols.items()})
    for n, grids in ((512, (64, 128, 64)), (8192, (492, 492, 492))):
        witness = dict(n=n, output_cells=6*n, input_digest='input'+str(n), output_digest='output'+str(n))
        host.append(witness)
        checks, dispatch = {}, {}
        for (name, symbol), grid, threads in zip(symbols.items(), grids, (256, 128, 256), strict=True):
            node = dict(symbol=symbol, grid=[grid, 1, 1], block=[threads, 1, 1], dynamic_shared_bytes=13824)
            dispatch[name] = dict(linear=True, matches=True, node_count=1, nodes=[node])
            checks[name] = dict(output_mismatches=0, stock_mismatches=0, guard_failures=0, input_failures=0)
        proof['shapes'].append(dict(witness, repeats=2, dispatch=dispatch, arms=checks))
    cases = []
    for n, copies, size in ((512, 8, 8912896), (8192, 1, 17825792), (512, 1, 1114112)):
        samples = []
        for j in range(12):
            cycle = [[j, 'stock', 'cta128', 101, 80, 100], [j, 'stock', 'cta256', 100, 91, 101],
                     [j, 'cta256', 'cta128', 91, 80, 92]]
            samples.extend(cycle[j%3:]+cycle[:j%3])
        cases.append(dict(n=n, copies=copies, weights_bytes=size, samples=samples,
                          checks=[deepcopy(proof['shapes'][0]) for _ in range(copies-1)]))
    timing = dict(warmups=32, launches=128, triplets=12, shapes=cases)
    return ref, frame(proof), dict(parity=proof, timing=timing, bandwidth=dict(before=arm(), after=arm()))


class StreamTests(unittest.TestCase):
    def test_graph_rates_and_conditional_selection(self):
        ref, baseline, row = sample()
        report = study.score(baseline, frame(row), ref)
        self.assertEqual(report['selection'], 'cta128')
        self.assertFalse(report['deployment'])
        rates = report['projections']['rotating_512']['cta128']
        self.assertEqual(rates['stock']['median_us'], 100)
        self.assertAlmostEqual(rates['candidate']['effective_weight_gb_s'], 1114112/80000)
        self.assertAlmostEqual(report['transfer_seconds'], .048)
        for interval in row['timing']['shapes'][0]['samples']:
            if interval[1] == 'cta256':
                interval[4] = 90
        self.assertEqual(study.score(baseline, frame(row), ref)['selection'], 'cta256')

    def test_large_regression_and_control_drift_veto_even_with_resident_win(self):
        ref, baseline, row = sample()
        primary, large, _ = row['timing']['shapes']
        for interval in large['samples']:
            if interval[1:3] == ['stock', 'cta128']:
                interval[4] = 104
        for interval in primary['samples']:
            if interval[1:3] == ['stock', 'cta256']:
                interval[5] = 120
        report = study.score(baseline, frame(row), ref)
        self.assertTrue(report['comparisons']['resident_512']['cta128_vs_stock']['faster'])
        self.assertEqual(report['selection'], 'stock')

    def test_wrong_launch_guard_input_and_output_reject_before_timing(self):
        for corrupt in (lambda w: w.update(repeats=True), lambda w: w.update(output_digest='different'),
                        lambda w: w['arms']['stock'].update(input_failures=1),
                        lambda w: w['arms']['cta128'].update(stock_mismatches=1),
                        lambda w: w['arms']['cta256'].update(guard_failures=1),
                        lambda w: w['dispatch']['cta256'].update(node_count=2),
                        lambda w: w['dispatch']['cta128']['nodes'][0].update(grid=[64, 1, 1]),
                        lambda w: w['dispatch']['cta128']['nodes'][0].update(dynamic_shared_bytes=0),
                        lambda w: w['dispatch']['cta256']['nodes'][0].update(symbol='example_t6')):
            ref, _, row = sample()
            corrupt(row['parity']['shapes'][0])
            with self.assertRaises(Invalid):
                study.device_proof(frame(row['parity']), ref)

    def test_changed_rotations_bandwidth_and_disordered_timing_are_not_scored(self):
        for corrupt in (lambda t: t.pop(), lambda t: t.reverse(), lambda t: t[0].update(weights_bytes=1114112),
                        lambda t: t[0]['checks'][-1]['arms']['cta128'].update(guard_failures=1),
                        lambda t: t[0]['samples'][1].__setitem__(1, 'cta128'),
                        lambda t: t[0]['samples'][3].__setitem__(5, float('nan')),
                        lambda t: t[0]['samples'].pop(), lambda t: t[1].update(copies=True)):
            ref, baseline, row = sample()
            corrupt(row['timing']['shapes'])
            with self.assertRaises((Invalid, ValueError)):
                study.score(baseline, frame(row), ref)
        ref, baseline, row = sample()
        row['bandwidth']['after']['validation']['destination_mismatches'] = 1
        with self.assertRaises(ValueError):
            study.score(baseline, frame(row), ref)

    def test_bad_parity_or_unexpected_stderr_never_launches_events(self):
        ref, baseline, row = sample()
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
