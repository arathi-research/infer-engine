import unittest
from itertools import repeat

from deep256_campaign_placement import observe_fixed
from deep256_panel import Invalid


_PROFILE = (
    'strata generate: expert cache auto: 12.22 GiB free, 2048 MiB reserved (+72 MiB for the draft head) -> 6400 slots',
    'strata generate: expert cache 6400 slots, 10.15 GiB of VRAM; policy is',
    '                 PROFILE, ranked by routing frequency, no eviction.',
    'strata generate: 13 expert-pool workers + the host thread',
    'FileExpertSource: mapped pinned cache complement ready: resident 10.15 GiB, pinned 10.15 GiB in 6 s; page-locked and mapped',
    'prefill: the CPU share is ON by default for prompt chunks up to 3072 tokens (the idle CPU takes some of the experts the GPU would stream).',
)


def _cache(hits, lookups, offloaded=0):
    line = f'strata serve: decode expert cache hit rate: {100.0 * hits / lookups:.1f}% ({hits} hits / {lookups} lookups)'
    if offloaded:
        routed = lookups + offloaded
        line += (f'; {offloaded} more read by the GPU over PCIe or from another GPU '
                 f'({100.0 * offloaded / routed:.1f}% of all {routed} routed)')
    return line


def _panel(*, offloads=True, pressure=True):
    lines, rows = list(_PROFILE), []
    writers = ((4, 3, 2, 1400, 1520, 80), (3, 2, 1, 1240, 1240, 40)) if offloads else (
        (4, 3, 2, 1400, 1600, 0), (3, 2, 1, 1280, 1280, 0))
    requests = [(2, 0, 0, 60, 80, 20), *writers, *repeat((2, 1, 1, 600, 640, 0), 20), (1, 0, 0, 30, 60, 4)]
    names = ['warm', *(f'writer-{i}' for i in range(22)), 'tool']
    for i, (name, (out, offered, accepted, hits, lookups, offloaded)) in enumerate(zip(names, requests, strict=True)):
        n = 28 + i
        rows.append(dict(name=name, n=n, cached=0, out=out,
                         native=dict(prompt_n=n, cache_n=0, predicted_n=out, draft_n=offered, draft_n_accepted=accepted)))
        lines.append(f'strata serve: prompt {n} tokens = 0 reused + {n} read in 59 ms (471.4 tok/s), '
                     f'{out} generated in 18 ms (113.0 tok/s), drafts accepted {accepted} of {offered}, 0 checkpoints')
        lines.append(_cache(hits if pressure else lookups, lookups, offloaded))
    return lines, rows


def _observe(lines, rows):
    return observe_fixed('\n'.join(lines), rows)


class MinimumExposureTest(unittest.TestCase):
    def test_writer_counters_include_bypass_but_exclude_warm_and_tool(self):
        lines, rows = _panel()
        self.assertEqual(_observe(lines, rows), dict(expert_slots=6400, experts=10240, pool_workers=13,
                                                   prefill_max=3072, prefill_nt=8, hits=14640, lookups=15560,
                                                   misses=1040, pool_misses=920, offloaded=120,
                                                   writers_with_misses=22, writers_offloaded=2))

    def test_zero_writer_offloads_or_misses_are_measurements(self):
        for pressure in (True, False):
            lines, rows = _panel(offloads=False, pressure=pressure)
            result = _observe(lines, rows)
            with self.subTest(pressure=pressure):
                self.assertEqual((result['offloaded'], result['writers_offloaded']), (0, 0))
                self.assertEqual((result['misses'], result['pool_misses'], result['writers_with_misses']),
                                 (1000, 1000, 21) if pressure else (0, 0, 0))

    def test_rejects_compensated_writer_route_errors(self):
        lines, rows = _panel()
        # Move one bypass entry between two writers, keeping all arm totals unchanged.
        first = len(_PROFILE) + 3
        lines[first], lines[first + 2] = _cache(1400, 1520, 79), _cache(1240, 1240, 41)
        with self.assertRaisesRegex(Invalid, 'writer route count'):
            _observe(lines, rows)

    def test_requires_full_roster_and_request_binding(self):
        lines, rows = _panel()
        for bad_rows in (rows[:-1], [rows[1], rows[0], *rows[2:]],
                         [rows[0], rows[1], rows[1], *rows[3:]],
                         [rows[0], dict(rows[1], out=5), *rows[2:]]):
            with self.subTest(), self.assertRaises(Invalid):
                _observe(lines, bad_rows)

    def test_validates_each_counter_even_outside_writer_aggregate(self):
        lines, rows = _panel()
        warm, writer, tool = len(_PROFILE) + 1, len(_PROFILE) + 3, len(lines) - 1
        for i in (warm, writer, tool):
            with self.subTest(i=i), self.assertRaises(Invalid):
                _observe(lines[:i] + lines[i + 1:], rows)
            with self.subTest(i=i), self.assertRaises(Invalid):
                _observe(lines[:i] + [lines[i]] + lines[i:], rows)
        for old, new in (('92.1%', '92.9%'), ('(5.0% of all', '(5.1% of all'),
                         ('1600 routed', '1601 routed'), ('80 more', '0 more'),
                         ('1400 hits', '1521 hits'), ('1520 lookups', '0 lookups')):
            changed = lines[:writer] + [lines[writer].replace(old, new)] + lines[writer + 1:]
            with self.subTest(old=old), self.assertRaises(Invalid):
                _observe(changed, rows)

    def test_requires_unique_native_profile_evidence(self):
        lines, rows = _panel()
        for i in range(len(_PROFILE)):
            with self.subTest(missing=i), self.assertRaises(Invalid):
                _observe(lines[:i] + lines[i + 1:], rows)
            with self.subTest(duplicate=i), self.assertRaises(Invalid):
                _observe(lines + [lines[i]], rows)
        for i, old, new in ((0, 'auto: 12.22 GiB', 'auto: arbitrary 12.22 GiB'),
                            (1, '6400 slots', '6300 slots'),
                            (2, 'PROFILE, ranked', 'OTHER, ranked'),
                            (3, '13 expert-pool', '12 expert-pool'),
                            (3, 'host thread', 'host thread (UNUSED: --no-pool)'),
                            (4, 'mapped pinned', 'pageable resident'),
                            (4, 'pinned 10.15', 'pinned 9.15'),
                            (4, 'page-locked and mapped', 'no device alias'),
                            (5, '3072 tokens', '1024 tokens'),
                            (5, '3072 tokens', '3072 tokens on this gfx12 card'),
                            (5, 'stream).', 'stream')):
            changed = lines[:i] + [lines[i].replace(old, new)] + lines[i + 1:]
            with self.subTest(new=new), self.assertRaises(Invalid):
                _observe(changed, rows)
        for slots in (0, 10240):
            with self.subTest(slots=slots), self.assertRaises(Invalid):
                _observe([line.replace('6400 slots', f'{slots} slots') for line in lines], rows)

    def test_rejects_contradictory_evidence_beside_valid_profile(self):
        lines, rows = _panel()
        for contradiction in (
            'strata generate: STRATA_VERIFY_DEVICE_HITS=1 -> pcie_frac 0.00 (on-device VRAM hit planning; pass --pcie-frac or STRATA_VERIFY_DEVICE_HITS=0 to override)',
            'strata serve: STRATA_VERIFY_DEVICE_HITS=1: planning VRAM expert hits on-device (--pcie-frac 0: no plan/PCIe flag waits)',
            'strata generate: PCIe probe: 19.3 GB/s host->device (best of 19.3 19.2 19.2 19.2) -> pcie_frac 0.53 (default 0.55)',
            "prefill: CPU share rule: the card's link reads 19.3 GB/s and 3840 of 10240 experts are not on it (6.5 GB, a stream floor of 337 ms), 13 pool workers: chunks up to 3072 tokens take the share, experts of up to 8 tokens go to the CPU.",
            'strata serve: PCIe share: start 0.15 from 13 pool workers (assumed 52 GB/s of expert bytes) and the 19.3 GB/s link (was 0.53)',
            'strata serve: draft costs: the PCIe share settled at 0.30; it is stored with this machine\'s table and fixed from the next request on',
            'prefill: the CPU share is off for this run: the host could not give buffers',
            'strata generate: allocation failed; trying a smaller expert cache: 6200 slots',
            'strata generate: WARNING: the whole resident RAM mode does not fit (short on RAM); 9.00 GiB kept in RAM',
            'FileExpertSource: pageable resident cache complement ready: resident 10.15 GiB, pinned 0.00 GiB in 6 s',
            '                 compulsory-miss (fills with whatever the run routes first).',
            '                 R4.2g PER-LAYER: each layer owns 160 slots (0..159).',
            'strata trace: read 28 tokens (never reused) in 59.0 ms',
            'pool trace: layer 1 miss 4',
            'prefill alloc trace: staging free 1000 MiB, dropped 12 MiB, asked 12 MiB',
            'strata serve: STRATA_ROUTE_TAIL_SKIP=7 is ON: a missed expert that every token of a verify window routes at rank 7 or lower is skipped (answers differ slightly); it is off when STRATA_ROUTE_TAIL_SKIP is not set or is 0',
            'strata serve: route tail skip: 1 missed experts skipped (1 entries) since the start',
        ):
            with self.subTest(contradiction=contradiction), self.assertRaises(Invalid):
                _observe(lines + [contradiction], rows)


if __name__ == '__main__':
    unittest.main()
