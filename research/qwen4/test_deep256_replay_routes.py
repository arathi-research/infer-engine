import json
import unittest

from deep256_panel import Invalid
import deep256_replay_routes as route


def line(layer, width, entries, declared=None):
    nd = len(entries)
    misses = sum(state == 0 for _, _, state in entries)
    if declared is not None:
        nd, misses = declared
    return f'{layer} {width} {nd} {misses} |' + ''.join(
        f' {expert}:{rows}:{state}' for expert, rows, state in entries) + '\n'


def cycle(width, entries):
    return [line(i, width, entries) for i in range(40)]


class RoutesTest(unittest.TestCase):
    def test_thresholds(self):
        for misses in (0, 1, 2, 6, 7, 14):
            entries = [(i, 1, 0 if i < misses else 1) for i in range(16)]
            for fraction in (0, 0.15, 1.0):
                with self.subTest(misses=misses, fraction=fraction):
                    result = route.replay(iter(cycle(2, entries)), fraction=fraction)
                    base = (misses * int(fraction * 256 + .5)) >> 8
                    minimum = max(1, base) if fraction and misses >= 2 else base
                    self.assertEqual(result['policies']['fraction']['distinct']['pcie'], base * 40)
                    self.assertEqual(result['policies']['fraction_min1']['entries']['pcie'], minimum * 40)
                    self.assertEqual(result['miss_histogram'], {str(misses): 40})
                    self.assertEqual(result['widths'], {'2': 1})
                    json.dumps(result)

    def test_last_misses_and_skips(self):
        # Last eligible miss has two rows; the final routed expert is skipped.
        entries = [(i, 2, 0 if i in (0, 6) else 1) for i in range(7)]
        entries += [(7, 1, 1), (8, 1, 2)]
        result = route.replay(cycle(2, entries))
        self.assertEqual(result['policies']['fraction']['entries']['pcie'], 0)
        self.assertEqual(result['policies']['fraction_min1']['entries']['pcie'], 80)
        self.assertEqual(result['policies']['fraction_min1']['entries']['skipped'], 40)
        self.assertEqual(result['exposure_deltas']['fraction_min1_vs_fraction'],
                         {'distinct': 40, 'entries': 80})
        self.assertEqual(route.replay(cycle(2, entries), fraction=0.001)
                         ['policies']['fraction_min1']['entries']['pcie'], 0)

    def test_reject_bad_stream(self):
        good = [(i, 1, 0) for i in range(8)]
        valid = cycle(1, good)
        invalid = [[], valid[:-1], valid[1:], [valid[1], valid[0]] + valid[2:],
                   valid[:10] + [line(10, 2, [(i, 2, 0) for i in range(8)])] + valid[11:],
                   [valid[0][:-1]] + valid[1:],
                   [line(0, 1, good, (9, 8))] + valid[1:],
                   [line(0, 1, good, (8, 7))] + valid[1:],
                   [line(0, 1, good[:-1] + [(0, 1, 0)])] + valid[1:],
                   [line(0, 1, good[:-1] + [(256, 1, 0)])] + valid[1:],
                   [line(0, 1, good[:-1] + [(7, 0, 0)])] + valid[1:],
                   [line(0, 1, [(i, 1, 2) for i in range(8)])] + valid[1:],
                   [line(0, 1, [(i, 1, 2 if i == 0 else 0) for i in range(8)])] + valid[1:],
                   [valid[0].replace('0 1 8 8', '0 1 8 8\r')] + valid[1:]]
        for rows in invalid:
            with self.subTest(case=invalid.index(rows)):
                with self.assertRaises(Invalid):
                    route.replay(iter(rows))

    def test_fraction_validation_and_multiple_cycles(self):
        entries = [(i, 1, 1) for i in range(8)]
        for value in (True, -1, 1.01, float('nan'), float('inf'), '0.5', 10**400):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(Invalid):
                    route.replay(cycle(1, entries), fraction=value)
        result = route.replay(iter(cycle(1, entries) + cycle(2, [(i, 2, 1) for i in range(8)])))
        self.assertEqual((result['windows'], result['layer_windows']), (2, 80))
        self.assertEqual(result['widths'], {'1': 1, '2': 1})
        self.assertEqual(result['policies']['cpu_only']['entries']['resident'], 960)


if __name__ == '__main__':
    unittest.main()
