import copy
import json
import unittest

from deep256_panel import Invalid
from deep256_replay_routes import replay
from deep256_route_exposure import analyze
from test_deep256_campaign_placement import panel


def fixture(misses=2, offload=40, mixed=False):
    lines, _ = panel(True)
    lines = lines[:9]
    rows, reports, stream = [], [], []
    for i in range(24):
        writer = 0 < i < 23
        widths = [1, 3] if mixed and writer and i % 2 == 0 else [3]
        accepted = 0 if len(widths) == 2 else 1
        name = 'warm' if i == 0 else 'tool' if i == 23 else f'writer-{i}'
        row = dict(name=name, n=30, cached=0, out=2,
                   native=dict(prompt_n=30, cache_n=0, predicted_n=2,
                               draft_n=2, draft_n_accepted=accepted))
        rows.append(row)
        lines.append(f'strata serve: prompt 30 tokens = 0 reused + 30 read in 59 ms (471.4 tok/s), 2 generated in 18 ms (113.0 tok/s), drafts accepted {accepted} of 2, 0 checkpoints')
        if i == 1:
            lines.append('strata serve: suffix drafts: 1 windows, 1 of 1 drafts accepted')
        route_lines = []
        for width in widths:
            for layer in range(40):
                entries = ' '.join(f'{j}:{width}:{0 if j < misses else 1}' for j in range(8))
                route_lines.append(f'{layer} {width} 8 {misses} | {entries}\n')
        routed = sum(widths) * 320
        missing = sum(widths) * 40 * misses
        off = min(offload, missing)
        hits, look = routed - missing, routed - off
        counter = f'strata serve: decode expert cache hit rate: {100 * hits / look:.1f}% ({hits} hits / {look} lookups)'
        if off:
            counter += f'; {off} more read by the GPU over PCIe or from another GPU ({100 * off / routed:.1f}% of all {routed} routed)'
        lines.append(counter)
        if writer:
            reports.append(replay(route_lines))
            stream.extend(route_lines)
    return '\n'.join(lines), rows, reports, stream


class RouteExposureTest(unittest.TestCase):
    def test_mixed_widths_bypass_and_merge(self):
        log, rows, reports, stream = fixture(mixed=True)
        result = analyze(log, rows, reports)
        self.assertEqual(result['replay'], replay(stream))
        self.assertTrue(result['screen'])
        self.assertEqual(result['affected_writers'], 22)
        self.assertEqual(result['placement']['offloaded'], 880)
        self.assertEqual(result['placement']['fractions'], [.53, .15, .30])
        self.assertEqual(result['miss_bins']['2-6'], result['replay']['layer_windows'])
        self.assertEqual(result['extra_entries_fraction'], .5)
        json.dumps(result, allow_nan=False)
        self.assertNotIn('writer-', json.dumps(result))

    def test_no_misses_or_real_offload(self):
        for misses in (0, 1):
            log, rows, reports, stream = fixture(misses=misses, offload=0)
            result = analyze(log, rows, reports)
            self.assertEqual(result['replay'], replay(stream))
            self.assertFalse(result['screen'])
            self.assertEqual(result['placement']['offloaded'], 0)
            self.assertEqual(result['affected_writers'], 0)
            self.assertEqual(result['extra_entries_fraction'], 0)

    def test_per_writer_not_just_overall(self):
        log, rows, reports, _ = fixture(mixed=True)
        reports[0], reports[1] = reports[1], reports[0]
        with self.assertRaises(Invalid):
            analyze(log, rows, reports)

    def test_invalid_reports(self):
        log, rows, reports, _ = fixture()
        for mutate in ('num', 'skipped', 'count', 'missing', 'delta'):
            bad = copy.deepcopy(reports)
            if mutate == 'num':
                bad[0]['fraction_num'] = 39
            elif mutate == 'skipped':
                bad[0]['policies']['cpu_only']['entries']['skipped'] = 1
            elif mutate == 'count':
                bad[0]['miss_histogram']['2'] += 1
            elif mutate == 'missing':
                bad.pop()
            else:
                bad[0]['exposure_deltas']['fraction_min1_vs_fraction']['entries'] += 1
            with self.subTest(mutate=mutate), self.assertRaises(Invalid):
                analyze(log, rows, bad)

    def test_affected_writer_and_fraction_gates(self):
        low_log, rows, low, _ = fixture(misses=2, offload=0)
        zero_log, _, zero, _ = fixture(misses=0, offload=0)
        high_log, _, high, _ = fixture(misses=8, offload=0)

        def combine(first, rest, number):
            low_lines = low_log.splitlines()
            other_lines = (zero_log if rest is zero else high_log).splitlines()
            positions = [i for i, line in enumerate(low_lines)
                         if line.startswith('strata serve: decode expert cache hit rate')]
            for pos in positions[number + 1:23]:
                low_lines[pos] = other_lines[pos]
            return analyze('\n'.join(low_lines), rows, first[:number] + rest[number:])

        self.assertFalse(combine(low, zero, 5)['screen'])
        self.assertTrue(combine(low, zero, 6)['screen'])
        self.assertFalse(combine(low, high, 6)['screen'])

    def test_fraction_cutoff_and_bins(self):
        for misses, screened, bin_name in ((2, True, '2-6'), (6, True, '2-6'), (7, False, '7+'), (8, False, '7+')):
            log, rows, reports, _ = fixture(misses=misses, offload=0)
            result = analyze(log, rows, reports)
            self.assertEqual(result['screen'], screened)
            self.assertEqual(result['miss_bins'][bin_name], result['replay']['layer_windows'])


if __name__ == '__main__':
    unittest.main()
