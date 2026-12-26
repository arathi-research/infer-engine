import json
import unittest

from deep256_campaign_placement import audit, observe
from deep256_panel import Invalid


def panel(hybrid=False):
    lines = [
        'strata generate: PCIe probe: 19.3 GB/s host->device (best of 19.3 19.2 19.2 19.2) -> pcie_frac 0.53 (default 0.55)',
        'strata generate: expert cache auto: 17.24 GiB free, 2048 MiB reserved (+72 MiB for the draft head) -> 9400 slots',
        'strata generate: expert cache 9400 slots, 14.92 GiB of VRAM; policy is',
        '                 PROFILE, ranked by routing frequency, no eviction.',
        'strata generate: 13 expert-pool workers + the host thread',
        "prefill: CPU share rule: the card's link reads 19.3 GB/s and 840 of 10240 experts are not on it (1.4 GB, a stream floor of 74 ms), 13 pool workers: chunks up to 3072 tokens take the share, experts of up to 8 tokens go to the CPU. STRATA_PREFILL_CPU_SHARE_AUTO=0 keeps 3,072 and 8; STRATA_PREFILL_CPU_SHARE_MAX / _NT set them by hand.",
        'prefill: the CPU share is ON by default for prompt chunks up to 3072 tokens (the idle CPU takes some of the experts the GPU would stream).',
    ]
    if hybrid:
        lines += ['strata serve: PCIe share: start 0.15 from 13 pool workers (assumed 52 GB/s of expert bytes) and the 19.3 GB/s link (was 0.53)',
                  'strata serve: PCIe share: the CPU pool takes 64 us per missed expert (27.0 GB/s of expert bytes), the link 19.3 GB/s -> pcie_frac 0.30 (was 0.15; --pcie-frac N fixes it, STRATA_PCIE_FRAC_DEFAULT=old keeps the start-up rule)']
    else:
        lines += [
            'strata generate: STRATA_VERIFY_DEVICE_HITS=1 -> pcie_frac 0.00 (on-device VRAM hit planning; pass --pcie-frac or STRATA_VERIFY_DEVICE_HITS=0 to override)',
            'strata serve: STRATA_VERIFY_DEVICE_HITS=1: planning VRAM expert hits on-device (--pcie-frac 0: no plan/PCIe flag waits)',
        ]
    rows = []
    for i, name in enumerate(['warm', *(f'writer-{i}' for i in range(22)), 'tool']):
        n = 28 + i
        rows.append(dict(name=name, n=n, cached=0, out=2,
                         native=dict(prompt_n=n, cache_n=0, predicted_n=2)))
        lines.append(f'strata serve: prompt {n} tokens = 0 reused + {n} read in 59 ms (471.4 tok/s), 2 generated in 18 ms (113.0 tok/s), drafts accepted 0 of 3, 0 checkpoints')
        counter = 'strata serve: decode expert cache hit rate: 90.0% (90 hits / 100 lookups)'
        if hybrid:
            counter += '; 100 more read by the GPU over PCIe or from another GPU (50.0% of all 200 routed)'
        lines.append(counter)
    return lines, rows


def run(lines, rows, hybrid=False):
    return audit('\n'.join(lines), rows, gpu_misses=hybrid)


class PlacementTest(unittest.TestCase):
    def test_writer_only_counts_and_profile(self):
        for hybrid in (False, True):
            lines, rows = panel(hybrid)
            result = run(lines, rows, hybrid)
            self.assertEqual((result['expert_slots'], result['prefill_max'], result['prefill_nt']), (9400, 3072, 8))
            self.assertEqual((result['hits'], result['lookups'], result['pool_misses']), (1980, 2200, 220))
            self.assertEqual(result['offloaded'], 2200 if hybrid else 0)
            self.assertEqual(result['misses'], 2420 if hybrid else 220)
            self.assertEqual(result['writers_with_misses'], 22)
            self.assertEqual(result['fractions'], [.53, .15, .30] if hybrid else [0.])
            json.dumps(result, allow_nan=False)

    def test_policy_and_fallback(self):
        stock, rows = panel()
        hybrid, _ = panel(True)
        variants = [stock + [stock[7]], stock[:8] + stock[9:],
                    stock + [stock[2]], stock + [stock[1]],
                    stock + ['strata generate: error; trying a smaller expert cache: 3 slots'],
                    stock + ['prefill: the CPU share is off for this run'],
                    stock + ['strata serve: PCIe share: changed'],
                    stock + [stock[0]], hybrid + [stock[8]]]
        for lines in variants:
            with self.subTest(lines=lines[-1]), self.assertRaises(Invalid):
                run(lines, rows, lines is variants[-1])

    def test_invalid_profiles(self):
        lines, rows = panel()
        for old, new in [('9400 slots', '9300 slots'), ('up to 8 tokens', 'up to 0 tokens'),
                         ('up to 3072 tokens (the idle', 'up to 1024 tokens (the idle'),
                         ('13 expert-pool workers', '12 expert-pool workers'),
                         ('PROFILE, ranked', 'OTHER, ranked'), ('19.3 GB/s host', 'bad GB/s host')]:
            altered = [line.replace(old, new) for line in lines]
            with self.subTest(old=old), self.assertRaises(Invalid):
                run(altered, rows)

    def test_zero_writer_pressure_and_missing_hybrid_offload(self):
        lines, rows = panel()
        for i, line in enumerate(lines):
            if 'decode expert cache hit rate' in line and 11 <= i < len(lines) - 2:
                lines[i] = 'strata serve: decode expert cache hit rate: 100.0% (100 hits / 100 lookups)'
        with self.assertRaisesRegex(Invalid, 'no nonresident writer routes'):
            run(lines, rows)
        lines, rows = panel(True)
        lines = [line.split('; 100 more')[0] for line in lines]
        with self.assertRaisesRegex(Invalid, 'zero GPU offloads across 220 nonresident writer routes'):
            run(lines, rows, True)
        with self.assertRaisesRegex(Invalid, 'incomplete native request counters'):
            run(lines[:-1], rows, True)

    def test_replay_preserves_zero_exposure_without_qualifying_a_live_arm(self):
        lines, rows = panel(True)
        log = '\n'.join(line.split('; 100 more')[0] for line in lines)
        result = observe(log, rows, gpu_misses=True, routes_per_row=20)
        self.assertEqual((result['misses'], result['pool_misses'], result['offloaded']), (220, 220, 0))
        with self.assertRaisesRegex(Invalid, 'zero GPU offloads'):
            audit(log, rows, gpu_misses=True)

    def test_route_check_accounts_for_bypass_and_rejects_compensating_writer_errors(self):
        lines, rows = panel(True)
        observe('\n'.join(lines), rows, gpu_misses=True, routes_per_row=40)
        # Keep the sum unchanged while moving one routed entry between two writers.
        writers = [i for i, line in enumerate(lines) if 'decode expert cache hit rate' in line][1:-1]
        for i, off, pct in zip(writers[:2], (99, 101), ('49.7', '50.2')):
            lines[i] = lines[i].replace('100 more', f'{off} more').replace(
                '50.0% of all 200', f'{pct}% of all {off + 100}')
        moved = '\n'.join(lines)
        self.assertEqual(observe(moved, rows, gpu_misses=True)['offloaded'], 2200)
        with self.assertRaisesRegex(Invalid, 'verified rows'):
            observe(moved, rows, gpu_misses=True, routes_per_row=40)

    def test_counter_and_binding_failures(self):
        lines, rows = panel(True)
        idx = next(i for i, line in enumerate(lines) if 'decode expert cache hit rate' in line)
        for replacement in ('strata serve: decode expert cache hit rate: broken',
                            lines[idx].replace('90.0%', '99.0%'),
                            lines[idx].replace('200 routed', '201 routed'),
                            lines[idx].replace('90 hits', '101 hits')):
            broken = lines.copy()
            broken[idx] = replacement
            with self.subTest(replacement=replacement), self.assertRaises(Invalid):
                run(broken, rows, True)
        with self.assertRaises(Invalid):
            run(lines[:idx] + [lines[idx]] + lines[idx:], rows, True)
        with self.assertRaises(Invalid):
            run(lines[:idx] + lines[idx + 1:], rows, True)
        rows[1]['native']['predicted_n'] = 3
        with self.assertRaises(Invalid):
            run(lines, rows, True)


if __name__ == '__main__':
    unittest.main()
