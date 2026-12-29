"""Synthetic only: never read host counters or wait on a real observation window."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deep256_panel import Invalid, digest
import deep256_paging_fences as fences


BOOT = '12345678-1111-2222-3333-444444444444'
USER = '/user.slice'
ACCOUNT = USER + '/user-7.slice'
MANAGER = ACCOUNT + '/user@7.service'
APP = MANAGER + '/app.slice'
WORKER = APP + '/picker-local.service'
OTHER = APP + '/other.scope'
TOP = '/system.slice'
PEER = USER + '/user-9.slice'
GROUPS = ('/', USER, ACCOUNT, MANAGER, APP, WORKER, OTHER, TOP, PEER)


def baseline():
    rows = []
    for i in range(61):
        start = i * 1_000_000_000 + (10 if i else 0)
        edge = dict(boot=BOOT, vmstat_pages=[100, 200], listed=True, members=[[5, 800]],
                    groups={name: [2, k] for k, name in enumerate(GROUPS, 1)})
        rows.append(dict(start_ns=start, end_ns=start+10, worker=WORKER, before=edge,
                         after=deepcopy(edge), memory_stat_pages={g: [9, 8] for g in GROUPS}))
    return rows


def activity(rows, index, group, reads, writes):
    for row in rows[index:]:
        for side in ('before', 'after'):
            row[side]['vmstat_pages'][0] += reads
            row[side]['vmstat_pages'][1] += writes
        for name, pair in row['memory_stat_pages'].items():
            if name == '/' or group == name or group.startswith(name + '/'):
                pair[0] += reads
                pair[1] += writes


class PagingFences(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)/'capture.json'

    def study(self, rows):
        self.path.write_text(json.dumps(dict(schema='paging-fences-v1', samples=rows, sha256=digest(rows))))
        return fences.study(self.path)

    def test_private_phase_reads_bind_process_and_group_without_filling_missing_counters(self):
        cg, proc = self.path.parent/'cg', self.path.parent/'proc'
        for name in GROUPS:
            group = cg/name[1:]
            group.mkdir(parents=True)
            (group/'memory.stat').write_text('pswpout 8\npgfault 30\npswpin 9\n')
        (cg/TOP[1:]/'memory.stat').write_text('pswpin 9\n')
        (cg/WORKER[1:]/'cgroup.procs').write_text('5\n')
        (proc/'sys/kernel/random').mkdir(parents=True)
        (proc/'sys/kernel/random/boot_id').write_text(BOOT)
        (proc/'vmstat').write_text('pswpin 100\npswpout 200\n')
        (proc/'5').mkdir()
        (proc/'5/stat').write_text('5 (process ) name) S ' + '0 '*18 + '800 0\n')
        (proc/'5/cgroup').write_text('0::' + WORKER + '\n')
        with patch.object(fences, '_CG', cg), patch.object(fences, '_PROC', proc), \
             patch.object(fences.os, 'getuid', return_value=7), patch.object(fences, '_now', side_effect=[0, 10]):
            row = fences.sample()
        self.assertEqual(row['before']['members'], [[5, 800]])
        self.assertEqual(row['after']['vmstat_pages'], [100, 200])
        self.assertEqual(row['memory_stat_pages'][WORKER], [9, 8])
        self.assertIsNone(row['memory_stat_pages'][TOP])
        rows = baseline()
        for boundary in rows:
            for key in ('before', 'after', 'memory_stat_pages'):
                boundary[key] = row[key]
        result = self.study(rows)
        self.assertTrue(result['quiet_preflight'])
        self.assertFalse(result['screen'])
        self.assertEqual(result['unknown_causes'], {'missing_counter': 60})

    def test_quiet_baseline_is_not_attribution_and_capture_never_overwrites(self):
        rows = baseline()
        with patch.object(fences, 'sample', side_effect=rows), \
             patch.object(fences, '_now', side_effect=[r['start_ns'] for r in rows[1:]]):
            fences.capture(self.path)
            with self.assertRaises(FileExistsError):
                fences.capture(self.path)
        result = fences.study(self.path)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o400)
        self.assertEqual(result['source_sha256'], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertTrue(result['quiet_preflight'])
        self.assertFalse(result['screen'])
        self.assertEqual(result['per_sibling']['reconciled_intervals'], 60)

    def test_each_cut_reconciles_without_adding_ancestors(self):
        rows = baseline()
        activity(rows, 1, WORKER, 1, 2)
        activity(rows, 1, OTHER, 0, 3)
        activity(rows, 1, PEER, 4, 0)
        activity(rows, 60, TOP, 1, 0)
        result = self.study(rows)
        self.assertTrue(result['screen'])
        self.assertFalse(result['quiet_preflight'])
        self.assertEqual(result['aggregate_only'], dict(covered_intervals=60, observed_pswpin_pages=6,
                                                        observed_pswpout_pages=5))
        self.assertEqual(result['per_sibling'], dict(reconciled_intervals=60, unknown_intervals=0,
                                                     positive_intervals=2, contributor_intervals=4))
        for private in (BOOT, USER, TOP, OTHER):
            self.assertNotIn(private, json.dumps(result))

    def test_balanced_total_is_not_a_directional_or_nested_reconciliation(self):
        for group in ('/', USER, ACCOUNT, APP, WORKER):
            with self.subTest(group=group):
                rows = baseline()
                activity(rows, 60, WORKER, 1, 0)
                rows[-1]['memory_stat_pages'][group] = [9, 9]
                result = self.study(rows)
                self.assertFalse(result['screen'])
                self.assertEqual(result['unknown_causes']['unattributed'], 1)

    def test_terminal_page_in_inside_final_scan_is_not_lost(self):
        rows = baseline()
        rows[-1]['after']['vmstat_pages'][0] += 1
        result = self.study(rows)
        self.assertFalse(result['quiet_preflight'])
        self.assertFalse(result['screen'])
        self.assertEqual(result['aggregate_only']['observed_pswpin_pages'], 1)
        self.assertEqual(result['unknown_causes']['skew'], 1)

    def test_resets_gaps_and_missing_global_read_are_not_quiet(self):
        for cause in ('global_reset', 'group_reset', 'gap', 'missing_global'):
            rows = baseline()
            row = rows[20]
            if cause == 'global_reset':
                row['before']['vmstat_pages'][1] -= 1
            elif cause == 'group_reset':
                row['memory_stat_pages'][PEER][0] -= 1
            elif cause == 'gap':
                row['end_ns'] = rows[21]['start_ns']
            else:
                row['after']['vmstat_pages'] = None
            with self.subTest(cause=cause):
                result = self.study(rows)
                self.assertIn(cause, result['unknown_causes'])
                self.assertFalse(result['quiet_preflight'])
                self.assertEqual(result['global_coverage'], cause == 'group_reset')

    def test_worker_generation_requires_boot_device_inode_and_process_start(self):
        for change in ('boot', 'device', 'inode', 'start', 'missing'):
            rows = baseline()
            edge = rows[35]['after']
            if change == 'boot':
                edge['boot'] = '8' + BOOT[1:]
            elif change == 'device':
                edge['groups'][WORKER][0] += 1
            elif change == 'inode':
                edge['groups'][WORKER][1] += 50
            elif change == 'start':
                edge['members'][0][1] += 1
            else:
                edge['members'] = None
            with self.subTest(change=change):
                result = self.study(rows)
                self.assertFalse(result['identity_stable'])
                self.assertFalse(result['quiet_preflight'])
                self.assertIn('identity', result['unknown_causes'])

    def test_partial_visibility_or_churn_cannot_prove_positive_attribution(self):
        for cause in ('missing_counter', 'missing_group', 'churn', 'overlap'):
            rows = baseline()
            activity(rows, 1, OTHER, 0, 1)
            if cause == 'missing_counter':
                rows[-1]['memory_stat_pages'][TOP] = None
            elif cause == 'missing_group':
                rows[-1]['after']['listed'] = False
            elif cause == 'churn':
                del rows[-1]['after']['groups'][TOP]
            else:
                for row in rows:
                    for side in ('before', 'after'):
                        row[side]['groups'][TOP] = row[side]['groups'][PEER]
            with self.subTest(cause=cause):
                result = self.study(rows)
                self.assertTrue(result['global_coverage'])
                self.assertIn(cause, result['unknown_causes'])
                self.assertFalse(result['screen'])

    def test_rejects_bad_rosters_types_truncation_and_content_drift(self):
        for change in ('nested', 'counter', 'bool', 'partial'):
            rows = baseline()
            if change == 'nested':
                # A child of a non-expanded sibling would count a parent twice.
                name = TOP + '/nested.scope'
                for edge in ('before', 'after'):
                    rows[0][edge]['groups'][name] = [2, 55]
                rows[0]['memory_stat_pages'][name] = [0, 0]
            elif change == 'counter':
                del rows[0]['memory_stat_pages'][OTHER]
            elif change == 'bool':
                rows[0]['before']['vmstat_pages'][1] = True
            else:
                rows.pop()
            with self.subTest(change=change), self.assertRaises(Invalid):
                self.study(rows)
        self.study(baseline())
        raw = self.path.read_bytes()
        for invalid in (raw[:-3], raw.replace(b'800', b'801', 1), b'{"samples":[],"samples":[]}'):
            self.path.write_bytes(invalid)
            with self.assertRaises(Invalid):
                fences.study(self.path)
