"""Portable cgroup cut and paging receipt edge cases."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import deep256_paging_locality as locality
from deep256_panel import Invalid
from deep256_revision_phases import account
from test_deep256_revision_phases import APP, PEER, TOP, owner, sample


_SECOND = 1_000_000_000


def _movement(boundary, group, reads, writes):
    for side in ('before', 'after'):
        vm = boundary[side]['vmstat_pages']
        vm[0] += reads
        vm[1] += writes
    for name, pair in boundary['memory_stat_pages'].items():
        if pair is not None and (name == '/' or group == name or group.startswith(name + '/')):
            pair[0] += reads
            pair[1] += writes


class PagingLocality(unittest.TestCase):
    def setUp(self):
        self.worker = owner('a', 51)
        self.a = sample(2, self.worker)
        self.b = sample(3, self.worker)

    def test_exact_directional_frontier_does_not_count_ancestors(self):
        _movement(self.b, PEER, 2, 0)
        _movement(self.b, TOP, 0, 7)
        _movement(self.b, self.worker['group'], 0, 3)
        reads = locality._locality(self.a, self.b, 0, 2, self.worker)
        writes = locality._locality(self.a, self.b, 1, 10, self.worker)
        self.assertEqual(reads['stable_subgroup_pages'], {'application_slice_other_children': 2})
        self.assertEqual(writes['top_level_pages'], {'system_slice': 7, 'user_slice': 3})
        self.assertEqual(writes['stable_subgroup_pages'], {'system_slice': 7, 'private_worker': 3})
        self.assertEqual(writes['unidentified_pages'], 0)
        for name in (PEER, self.worker['unit'], self.worker['boot']):
            self.assertNotIn(name, json.dumps([reads, writes]))

    def test_churn_stops_descent_at_an_exact_ancestor(self):
        _movement(self.b, PEER, 0, 3)
        _movement(self.b, TOP, 0, 7)
        for side in ('before', 'after'):
            self.b[side]['groups'][PEER][1] += 100
        result = locality._locality(self.a, self.b, 1, 10, self.worker)
        self.assertEqual(result['top_level_pages'], {'user_slice': 3, 'system_slice': 7})
        self.assertEqual(result['stable_subgroup_pages'], {'system_slice': 7})
        self.assertEqual(result['unidentified_within'], {'application_slice': 3})
        self.assertEqual(result['unidentified_causes'], {'changed_cut': 3})

    def test_partial_roster_is_not_complete_from_a_mandatory_child(self):
        # A stock target was dynamically absent at the release fence. The
        # root still has real sibling evidence, but the next cut does not.
        left = sample(1, None)
        _movement(self.b, PEER, 0, 3)
        result = locality._locality(left, self.b, 1, 3, self.worker)
        self.assertEqual(result['top_level_pages'], {'user_slice': 3})
        self.assertEqual(result['unidentified_within'], {'user_slice': 3})
        self.assertEqual(result['unidentified_causes'], {'unobserved_cut': 3})

    def test_missing_or_unbalanced_counter_does_not_create_a_remainder(self):
        _movement(self.b, TOP, 2, 7)
        once = deepcopy(self.b)
        once['memory_stat_pages']['/'][1] -= 1
        reads = locality._locality(self.a, once, 0, 2, self.worker)
        writes = locality._locality(self.a, once, 1, 7, self.worker)
        self.assertEqual(reads['stable_subgroup_pages'], {'system_slice': 2})
        self.assertEqual(writes['unidentified_causes'], {'unbalanced_root': 7})
        self.b['memory_stat_pages'][TOP] = None
        self.assertEqual(locality._locality(self.a, self.b, 1, 7, self.worker)['unidentified_causes'],
                         {'unbalanced_cut': 7})

    def test_host_accounting_counts_in_scan_movement_without_attribution(self):
        names = ('stock', 'drained', 'A1-ready', 'A1-graded', 'A1-released', 'returned')
        samples = [sample(i if i != 4 else 7, self.worker if i in (2, 3) else None) for i in range(len(names))]
        # Move the release fence earlier than the return while keeping its
        # stock target absent, as in the actual capture.
        samples[4].update(start_ns=400, end_ns=410)
        for item in samples[2:]:
            _movement(item, TOP, 0, 7)
        for item in samples[3:]:
            _movement(item, PEER, 2, 0)
        rows = [dict(at=i + 1, phase=name, sample=value) for i, (name, value) in enumerate(zip(names, samples))]
        for extra in (0, 1):
            samples[-1]['after']['vmstat_pages'][0] += extra
            raw = b''.join(json.dumps(row).encode() + b'\n' for row in rows)
            phases = account(raw, [json.dumps(self.worker).encode()], ('A1',))
            proof = dict(phases=phases, paging=dict(swap_in_pages=2 + extra, swap_out_pages=7))
            result = locality._account(rows, proof, ('A1',), {}, {}, {'A1': self.worker})
            self.assertEqual(result['screen'], extra == 0)
            self.assertEqual(result['unidentified_pages'], {'pswpin': extra, 'pswpout': 0})
            startup, graded = result['positive_gaps']
            self.assertEqual((startup['arm'], startup['phase'], startup['pswpout']['pages']), ('A1', 'startup', 7))
            self.assertEqual((graded['phase'], graded['pswpin']['pages']), ('graded', 2))


def _resource_rows():
    rows = []
    start, reads, writes = 1, 20, 10
    for end, read, write in ((2, 0, 2), (4, 0, 3), (6, 2, 4), (10, 0, 5), (11, 0, 6)):
        reads += read
        writes += write
        rows.append(dict(end_ns=end * _SECOND, pswpin=reads, pswpout=writes,
                         paging=dict(end_ns=end * _SECOND, elapsed_ns=(end - start) * _SECOND,
                                     delta_pswpin=read, delta_pswpout=write, interval_bytes=4096 * (read + write),
                                     swap_in_pages=reads - 20, swap_out_pages=writes - 10)))
        start = end
    return rows


class ResourceReceipts(unittest.TestCase):
    def test_bind_ready_and_counter_range_clipping(self):
        intervals = locality._resource_intervals(_resource_rows(), 4096)
        self.assertEqual(locality._resource_location(intervals, (3, 9), 1, 11, 32),
                         dict(matched_intervals=5, observed_pages=19, outside_resource_pages=2,
                              relative_pages=dict(before_bind=1, bind_overlap=3, between_bind_and_ready=4,
                                                  ready_overlap=5, after_ready=6)))
        self.assertEqual(locality._resource_location(intervals, (3, 9), 0, 19, 23),
                         dict(matched_intervals=1, observed_pages=2, outside_resource_pages=2,
                              relative_pages=dict(between_bind_and_ready=2)))

    def test_counter_continuity_rejects_reordered_or_missing_ticks(self):
        rows = _resource_rows()
        for damaged in (rows[1:], [rows[0], *rows[2:]], [rows[0], rows[2], rows[1], *rows[3:]]):
            with self.subTest(damaged=damaged), self.assertRaises(Invalid):
                locality._resource_intervals(damaged, 4096)

    def test_pin_checks_the_file_bytes_not_reserialized_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'resources.jsonl'
            raw = b'{"paging": {}}\n'
            path.write_bytes(raw)
            expected = sha256(raw).hexdigest()
            def decode():
                data = path.read_bytes()
                return locality._pinned_rows(data, sha256(data).hexdigest(), expected)

            self.assertEqual(decode(), [{'paging': {}}])
            path.write_bytes(b'{"paging":{}}\n')
            with self.assertRaises(Invalid):
                decode()
            truncated = raw[:-1]
            truncated_sha = sha256(truncated).hexdigest()
            with self.assertRaises(Invalid):
                locality._pinned_rows(truncated, truncated_sha, truncated_sha)
