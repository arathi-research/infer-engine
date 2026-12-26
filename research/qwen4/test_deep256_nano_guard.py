"""CPU-only Nano paging policy and worker evidence edges."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
try:
    import picker_paging
    from deep256_nano_guard import worker
finally:
    sys.path.pop(0)


SECOND = 1_000_000_000
PAGE = 4096
OWNER = dict(group='/user.slice/nano.service', invocation='a'*32, inode=1234)


def clean_worker():
    return {**OWNER, 'status': 'observed', 'memory.swap.max': '0', 'memory.swap.current': 0,
            'memory.stat': dict(pswpin=0, pswpout=0), 'memory.events': dict(oom=0, oom_kill=0)}


class HostPaging(unittest.TestCase):
    def setUp(self):
        self.row = dict(boot='boot-a', end_ns=SECOND, pswpin=45, pswpout=120, oom_kill=1)
        self.pager = picker_paging.Paging(PAGE, self.row, max_gap_ns=3_000_000_000)

    def sample(self, reads=0, writes=0, dt=SECOND):
        self.row['end_ns'] += dt
        self.row['pswpin'] += reads
        self.row['pswpout'] += writes
        return self.pager.observe(self.row)

    def test_observed_host_traffic_warns_without_disqualifying_clean_worker(self):
        for reads, writes in ((1, 0), (0, 5978), (0, 17665)):
            with self.subTest(reads=reads, writes=writes):
                event = self.sample(reads, writes)
                self.assertIsNone(worker(clean_worker(), OWNER))
                self.assertTrue(event['warning'])
                self.assertEqual(event['violations'], [])
                self.assertEqual((event['delta_pswpin'], event['delta_pswpout']), (reads, writes))
                self.assertEqual(event['interval_bytes'], (reads + writes) * PAGE)
        quiet = self.sample()
        self.assertFalse(quiet['warning'])
        self.assertEqual((quiet['swap_in_pages'], quiet['swap_out_pages']), (1, 23643))

    def test_four_mib_per_second_must_be_continuous_for_thirty_seconds(self):
        for _ in range(29):
            self.assertEqual(self.sample(reads=1024)['violations'], [])
        self.assertEqual(self.sample(reads=1023)['violations'], [])
        for _ in range(14):
            self.assertEqual(self.sample(1024, 1024, dt=2*SECOND)['violations'], [])
        self.assertEqual(self.sample(writes=1024)['violations'], [])
        self.assertIn('sustained_paging', self.sample(writes=1024)['violations'])

    def nearly_full_window(self):
        first = self.sample(writes=(1 << 30) // PAGE - 1)
        self.assertEqual(first['violations'], [])
        for _ in range(58):
            self.assertEqual(self.sample()['violations'], [])

    def test_one_gib_burst_counts_both_directions(self):
        self.nearly_full_window()
        self.assertIn('burst_paging', self.sample(reads=1)['violations'])

    def test_burst_expires_at_sixty_seconds(self):
        self.nearly_full_window()
        self.assertEqual(self.sample()['violations'], [])
        last = self.sample(reads=1)
        self.assertEqual(last['violations'], [])
        self.assertEqual(last['rolling_bytes'], PAGE)

    def test_sampling_gap_at_three_seconds(self):
        self.assertEqual(self.sample(dt=3*SECOND-1)['violations'], [])
        self.assertIn('sampling_gap', self.sample(dt=3*SECOND)['violations'])

    def test_new_host_oom_kill(self):
        self.assertEqual(self.sample()['violations'], [])
        self.row['oom_kill'] += 1
        self.assertIn('host_oom_kill', self.sample()['violations'])

    def test_boot_change_counter_rollback_or_nonadvancing_clock(self):
        self.sample(2, 2)
        for key in ('boot', 'pswpin', 'pswpout', 'oom_kill', 'end_ns'):
            row = dict(self.row, end_ns=self.row['end_ns'] + SECOND)
            row[key] = 'boot-b' if key == 'boot' else self.row[key] - 1
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.pager.observe(row)
        with self.assertRaises(RuntimeError):
            self.pager.observe(self.row)

    def test_missing_host_evidence(self):
        for key in self.row:
            row = dict(self.row, end_ns=self.row['end_ns'] + SECOND)
            del row[key]
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.pager.observe(row)


class WorkerEvidence(unittest.TestCase):
    def test_swap_limit_current_and_identity_are_independent_requirements(self):
        for key, value in (('memory.swap.max', 'max'), ('memory.swap.max', '4096'),
                           ('memory.swap.current', PAGE), ('status', 'missing'),
                           ('group', '/user.slice/other.service'), ('invocation', 'b'*32), ('inode', 1235)):
            cg = clean_worker()
            cg[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                worker(cg, OWNER)

    def test_past_swap_or_oom_is_fatal_even_with_zero_current_swap(self):
        for section, keys in (('memory.stat', ('pswpin', 'pswpout')), ('memory.events', ('oom', 'oom_kill'))):
            for key in keys:
                cg = clean_worker()
                cg[section][key] = 1
                with self.subTest(key=key), self.assertRaises(RuntimeError):
                    worker(cg, OWNER)

    def test_missing_worker_evidence(self):
        for key in clean_worker():
            cg = clean_worker()
            del cg[key]
            with self.subTest(key=key), self.assertRaises((KeyError, RuntimeError)):
                worker(cg, OWNER)
        for section in ('memory.stat', 'memory.events'):
            for key in clean_worker()[section]:
                cg = clean_worker()
                del cg[section][key]
                with self.subTest(section=section, key=key), self.assertRaises((KeyError, RuntimeError)):
                    worker(cg, OWNER)
        for key in OWNER:
            owner = OWNER.copy()
            del owner[key]
            with self.subTest(owner_key=key), self.assertRaises((KeyError, RuntimeError)):
                worker(clean_worker(), owner)


if __name__ == '__main__':
    unittest.main()
