"""Local procfs-format fixtures; no worker, system procfs reads or waits."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import tempfile
import unittest

from deep256_panel import Invalid, digest
import deep256_reclaim_baseline as reclaim


BOOT = '12345678-1111-2222-3333-444444444444'
WORKER = '/user.slice/user-7.slice/user@7.service/app.slice/picker-local.service'
SECOND = 1_000_000_000
TARGET = 65 << 28
VMSTAT = '''pswpin 7
pswpout 9
pgscan_kswapd 6000
pgscan_direct 200
pgsteal_kswapd 5500
pgsteal_direct 100
compact_stall 18
thp_fault_alloc 40
thp_fault_fallback 5
'''
MEMINFO = '''MemFree:            20971520 kB
MemAvailable:       36700160 kB
Cached:                 8000 kB
Shmem:                   500 kB
Dirty:                   300 kB
Writeback:               200 kB
'''
BUDDY = '''Node 0, zone      DMA  0 0 0 0 0 0 0 0 0 0 9000
Node 0, zone   Normal  0 0 0 0 0 0 0 0 90000 8000 0
Node 1, zone   Normal  0 0 0 0 0 0 0 0 0 0 160
'''
PSI = '''some avg10=0.17 avg60=0.10 avg300=0.03 total=500000
full avg10=0.07 avg60=0.05 avg300=0.01 total=300000
'''


def stock(start, *, member_start=851, boot=BOOT):
    groups = {str(g): [17, i] for i, g in enumerate(PurePosixPath(WORKER).parents, 1)}
    groups[WORKER] = [17, 81]
    edge = dict(boot=boot, vmstat_pages=[7, 9], groups=groups, listed=True, members=[[715, member_start]])
    return reclaim._project_stock(dict(start_ns=start, end_ns=start + 1, worker=WORKER,
                                       before=edge, after=deepcopy(edge),
                                       memory_stat_pages={k: [0, 0] for k in groups}))


class ReclaimBaseline(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root/'census.json'
        self.proc, self.thp = self.root/'proc', self.root/'thp'
        for path, text in (('proc/sys/kernel/random/boot_id', BOOT + '\n'), ('proc/vmstat', VMSTAT),
                           ('proc/meminfo', MEMINFO), ('proc/buddyinfo', BUDDY), ('proc/pressure/memory', PSI),
                           ('thp/enabled', 'always [madvise] never\n'),
                           ('thp/defrag', 'always defer [defer+madvise] madvise never\n')):
            path = self.root/path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='ascii')
        self.raw = reclaim._sample(self.proc, self.thp, 4096)

    def at(self, start):
        return dict(deepcopy(self.raw), start_ns=start, end_ns=start + 2)

    def baseline(self):
        return [dict(stock_before=stock(t), kernel=self.at(t + 2), stock_after=stock(t + 5))
                for t in range(0, 61 * SECOND, SECOND)]

    def sealed(self, rows, *, claimed=None):
        if self.path.exists():
            self.path.chmod(0o600)
        raw = json.dumps(dict(schema='reclaim-baseline-v1', samples=rows,
                              sha256=digest(rows) if claimed is None else claimed)).encode('ascii')
        self.path.write_bytes(raw)
        self.path.chmod(0o400)
        return raw

    def test_normal_large_blocks_use_base_page_size_and_exclude_other_zones_and_orders(self):
        result = reclaim.summarize((self.at(0), self.at(SECOND)))
        self.assertEqual(result['normal_buddy_min_2mib_bytes'], TARGET)
        self.assertTrue(result['free_large_blocks_cover_16_25_gib'])
        self.assertEqual(result['meminfo_min_kib']['MemFree'], 20971520)
        self.assertEqual(result['meminfo_min_kib']['MemAvailable'], 36700160)
        self.assertEqual(result['clean_file_cache_proxy_min_kib'], 7000)
        self.assertEqual(result['thp_modes'], {'enabled': ['madvise'], 'defrag': ['defer+madvise']})

        (self.proc/'buddyinfo').write_text('Node 0, zone  Normal 0 0 0 0 6000 3 2\n')
        row = reclaim._sample(self.proc, self.thp, 65536)
        result = reclaim.summarize((dict(row, start_ns=0, end_ns=2),
                                    dict(row, start_ns=SECOND, end_ns=SECOND+2)))
        self.assertEqual(result['normal_buddy_max_2mib_bytes'], 14 << 20)
        self.assertFalse(result['free_large_blocks_cover_16_25_gib'])

    def test_phase_aggregates_remain_valid_across_unequal_gaps_without_claiming_quiet(self):
        a, b, c = self.at(0), self.at(SECOND // 3), self.at(8 * SECOND)
        b['vmstat_after']['pgscan_direct'] += 3
        c['vmstat']['pgscan_direct'] += 7
        c['vmstat_after']['pgscan_direct'] += 11
        c['vmstat_after']['compact_stall'] += 2
        c['psi_total_us']['full'] += 40
        c['meminfo_kib']['MemFree'] -= 4000
        result = reclaim.summarize((a, b, c))
        self.assertTrue(result['counter_coverage'])
        self.assertEqual(result['vmstat_delta']['pgscan_direct'], 11)
        self.assertEqual(result['vmstat_delta']['pgscan_kswapd'], 0)
        self.assertEqual(result['vmstat_delta']['compact_stall'], 2)
        self.assertEqual(result['vmstat_delta']['pswpout'], 0)
        self.assertEqual(result['psi_delta_us'], {'some': 0, 'full': 40})
        self.assertEqual(result['meminfo_min_kib']['MemFree'], 20967520)
        self.assertFalse(result['quiet'])

    def test_missing_counter_reset_or_boot_change_never_zero_fills(self):
        for defect in ('missing_swap', 'reset_then_recover', 'boot_change'):
            with self.subTest(defect=defect):
                a, b, c = (self.at(i * SECOND // 2) for i in range(3))
                if defect == 'missing_swap':
                    b['vmstat']['pswpin'] = None
                elif defect == 'reset_then_recover':
                    b['vmstat_after']['pswpin'] = 1
                else:
                    b['boot_after'] = digest('aaaaaaaa-1111-2222-3333-444444444444')
                result = reclaim.summarize((a, b, c))
                self.assertIsNone(result['vmstat_delta']['pswpin'])
                self.assertEqual(result['counter_resets'], ['pswpin'] if defect == 'reset_then_recover' else [])
                self.assertFalse(result['counter_coverage'])
                self.assertFalse(result['quiet'])

    def test_optional_counter_reset_blocks_a_complete_phase_claim(self):
        a, b = self.at(0), self.at(SECOND)
        b['vmstat']['thp_fault_fallback'] = 1
        result = reclaim.summarize((a, b))
        self.assertEqual(result['counter_resets'], ['thp_fault_fallback'])
        self.assertFalse(result['counter_coverage'])
        self.assertEqual(result['vmstat_delta']['pswpout'], 0)

    def test_unavailable_optional_mode_and_unobservable_normal_zone_are_distinct(self):
        (self.thp/'defrag').unlink()
        (self.proc/'buddyinfo').write_text('Node 0, zone DMA 0 0 0 0 0 0 0 0 0 8000\n')
        self.raw = reclaim._sample(self.proc, self.thp, 4096)
        result = reclaim.summarize((self.at(0), self.at(SECOND)))
        self.assertFalse(result['thp_modes_complete'])
        self.assertEqual(result['thp_modes']['enabled'], ['madvise'])
        self.assertTrue(result['counter_coverage'])
        self.assertFalse(result['gauge_coverage'])
        self.assertIsNone(result['free_large_blocks_cover_16_25_gib'])
        self.assertFalse(result['quiet'])

    def test_study_checks_every_tick_and_preserves_a_quiet_capacity_failure(self):
        rows = self.baseline()
        raw = self.sealed(rows)
        result = reclaim.study(self.path)
        self.assertEqual(result['source_sha256'], sha256(raw).hexdigest())
        self.assertTrue(result['screen'])
        self.assertEqual(result['passive_duration_ns'], 60 * SECOND + 6)
        self.assertNotIn(WORKER.encode(), raw)
        self.assertNotIn(BOOT.encode(), raw)

        rows[20]['kernel']['normal_buddy_blocks_by_order'][9] -= 1
        self.sealed(rows)
        result = reclaim.study(self.path)
        self.assertEqual(result['normal_buddy_min_2mib_bytes'], TARGET - (2 << 20))
        self.assertTrue(result['quiet'])
        self.assertFalse(result['screen'])

    def test_two_second_gap_and_worker_turnover_block_an_otherwise_quiet_capture(self):
        rows = self.baseline()
        tick = 30
        late = (tick + 1) * SECOND - 6
        rows[tick] = dict(stock_before=stock(late), kernel=self.at(late + 2), stock_after=stock(late + 5))
        self.sealed(rows)
        result = reclaim.study(self.path)
        self.assertEqual(result['passive_max_gap_ns'], 2 * SECOND)
        self.assertEqual(result['passive_swap_delta_pages'], {'pswpin': 0, 'pswpout': 0})
        self.assertFalse(result['cadence_complete'])
        self.assertFalse(result['quiet'])

        rows = self.baseline()
        rows[tick]['stock_after'] = stock(tick * SECOND + 5, member_start=852)
        self.sealed(rows)
        result = reclaim.study(self.path)
        self.assertTrue(result['cadence_complete'])
        self.assertFalse(result['identity_stable'])
        self.assertFalse(result['quiet'])

    def test_paging_inside_the_terminal_stock_fence_is_not_lost(self):
        rows = self.baseline()
        rows[-1]['stock_after']['after']['pages'][1] += 3
        self.sealed(rows)
        result = reclaim.study(self.path)
        self.assertEqual(result['vmstat_delta']['pswpout'], 0)
        self.assertEqual(result['passive_swap_delta_pages'], {'pswpin': 0, 'pswpout': 3})
        self.assertFalse(result['quiet'])

    def test_capture_is_exclusive_and_study_rejects_unsealed_or_changed_evidence(self):
        rows = self.baseline()
        raw = self.sealed(rows)
        with self.assertRaises(FileExistsError):
            reclaim.capture(self.path)
        self.assertEqual(self.path.read_bytes(), raw)
        self.path.chmod(0o600)
        with self.assertRaises(Invalid):
            reclaim.study(self.path)
        self.sealed(rows, claimed='0' * 64)
        with self.assertRaises(Invalid):
            reclaim.study(self.path)
        self.sealed(rows[:-1])
        with self.assertRaises(Invalid):
            reclaim.study(self.path)

    def test_malformed_proc_roster_is_invalid_not_an_observed_zero(self):
        (self.proc/'vmstat').write_text(VMSTAT + 'pswpin 0\n')
        with self.assertRaises(Invalid):
            reclaim._sample(self.proc, self.thp, 4096)
        row = self.at(0)
        row['vmstat']['pswpin'] = False
        with self.assertRaises(Invalid):
            reclaim.summarize((row, self.at(SECOND)))


if __name__ == '__main__':
    unittest.main()
