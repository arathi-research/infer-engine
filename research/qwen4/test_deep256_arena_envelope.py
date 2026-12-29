import unittest

import deep256_arena_envelope as arena
from deep256_panel import Invalid

_GIB = 1 << 30
_SLOTS = 9000
_KEPT = 4000


def _log():
    # Synthetic layout with some lendable GPU slots not backed by host RAM.
    gib = (arena.PAIRS - _SLOTS + _KEPT) * arena.BLOB / _GIB
    blob_mb = arena.BLOB / 1_000_000
    return '\n'.join((
        f'strata generate: native pack: synthetic experts (largest blob {blob_mb:.2f} MB), '
        'token embedding Q5_K in mapped host memory (300 MiB, 2.9 s)',
        'strata: the PLE table (9.1 GiB) was not locked in RAM: reclaimable',
        'strata generate: PLE table loaded (not locked) (--ple-io ram) in 7.5 s',
        'strata generate: experts via mmap (--mmap-experts; the GGUF shards in place, no experts.bin)',
        f'FileExpertSource: allocating {gib:.2f} GiB page-locked cache complement',
        f'FileExpertSource: mapped pinned cache complement ready: resident {gib:.2f} GiB, '
        f'pinned {gib:.2f} GiB in 6 s; page-locked and mapped',
        f"FileExpertSource: {_KEPT} of the prompt path's {_KEPT + 700} lendable slots keep their experts in RAM "
        'too (the others are read from the file when lent: not enough RAM for them)',
        f'strata generate: resident RAM mode: {gib:.2f} GiB of experts in RAM (page-locked), {_SLOTS} in the GPU '
        'cache; adaptive swaps exchange them with the GPU cache (no file reads)',
        'strata serve: 1800 MiB of VRAM free with everything loaded',
    ))


def _worker(charge, swap=0):
    return dict(cg={'memory.current': charge, 'memory.swap.current': swap})


class ArenaEnvelopeTest(unittest.TestCase):
    def test_credit_uses_locked_complement_once_and_not_file_cache(self):
        loader = arena._loader(_log(), _SLOTS)
        self.assertEqual(loader['covered_pairs'], 5240)
        locked = 5240 * arena.BLOB
        self.assertEqual(loader['complement_locked_bytes'], locked)
        self.assertFalse(loader['ple_locked'])
        lo, hi = loader['complement_reported_bounds_bytes']
        self.assertLess(lo, locked)
        self.assertLess(locked, hi)
        resources = dict(available_bytes=40 * _GIB, peak_bytes=16 * _GIB, gpu_free_mib=1900)
        rows = (_worker(charge) for charge in (15 * _GIB, 17 * _GIB, 16 * _GIB))
        result = arena._start(loader, resources, rows)
        incremental = result['incremental']
        no_credit = result['no_credit']
        self.assertEqual(incremental['extra_retained_bytes'], (_SLOTS - _KEPT) * arena.BLOB)
        self.assertEqual(no_credit['extra_retained_bytes'], 40 * 256 * arena.BLOB)
        self.assertEqual(no_credit['worker_upper_bytes'], 19 * _GIB + 40 * 256 * arena.BLOB)
        self.assertEqual(no_credit['worker_upper_bytes'] - incremental['worker_upper_bytes'], locked)
        self.assertEqual(incremental['available_lower_bytes'] - no_credit['available_lower_bytes'], locked)
        self.assertEqual(no_credit['gpu_free_mib'], 1800)
        self.assertTrue(result['screen'])

    def test_incremental_pass_does_not_override_no_credit_failure(self):
        loader = arena._loader(_log(), _SLOTS)
        resources = dict(available_bytes=24 * _GIB, peak_bytes=16 * _GIB, gpu_free_mib=1740)
        result = arena._start(loader, resources, [_worker(16 * _GIB)])
        self.assertLess(result['no_credit']['available_lower_bytes'], 8 * _GIB)
        self.assertTrue(result['incremental']['screen'])
        self.assertFalse(result['screen'])

    def test_inclusive_limits_and_swap(self):
        stock = dict(available_bytes=10 * _GIB, peak_bytes=51 * _GIB, gpu_free_mib=1536, swap_bytes=0)
        self.assertTrue(arena._envelope(stock, 0)['screen'])
        for field, delta in (('available_bytes', -1), ('peak_bytes', 1), ('gpu_free_mib', -1), ('swap_bytes', 1)):
            with self.subTest(field=field):
                self.assertFalse(arena._envelope(dict(stock, **{field: stock[field] + delta}), 0)['screen'])

    def test_printed_sizes_bound_not_truncate(self):
        # 0.1 unit at one printed decimal spans 0.05..0.15 units.
        self.assertEqual(arena._bounds('0.1', 1001), (50, 151))
        self.assertEqual(arena._bounds('0', 1001), (0, 501))

    def test_loader_rejects_slot_drift_or_unproven_lock_state(self):
        text = _log()
        changes = dict(coverage=text.replace('4000 of the prompt', '3900 of the prompt'),
                       ple=text.replace('loaded (not locked)', 'loaded (locked)'),
                       complement=text.replace('ready: resident', 'ready: pageable'),
                       vram=text + '\nstrata serve: 1800 MiB of VRAM free with everything loaded')
        for field, changed in changes.items():
            with self.subTest(field=field), self.assertRaises(Invalid):
                arena._loader(changed, _SLOTS)
        with self.assertRaises(Invalid):
            arena._loader(text, _SLOTS + 1)


if __name__ == '__main__':
    unittest.main()
