"""Synthetic phase journals; no worker, system counters or private fixtures required."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import deep256_paging_fences as fences
from deep256_panel import Invalid
from deep256_revision_phases import analyze


BOOT = '76543210-1234-1234-1234-123456789012'
USER = '/user.slice'
ACCOUNT = USER + '/user-7.slice'
MANAGER = ACCOUNT + '/user@7.service'
APP = MANAGER + '/app.slice'
STOCK = APP + '/picker-local.service'
PEER = APP + '/other.scope'
TOP = '/system.slice'
PHASES = ('stock', 'drained', 'S1-ready', 'S1-graded', 'S1-released',
          'S2-ready', 'S2-graded', 'S2-released', 'returned')


def owner(letter, inode):
    unit = 'deep256-' + letter*20 + '.service'
    return dict(unit=unit, group=APP + '/' + unit, boot=BOOT, inode=inode, invocation=letter*32)


def sample(i, trial):
    worker = trial['group'] if trial else STOCK
    live = i not in (1, 4, 7)
    groups = {g: [7, k] for k, g in enumerate(('/', TOP, USER, ACCOUNT, MANAGER, APP, PEER), 1)}
    groups[worker] = [7, trial['inode'] if trial else 100+i] if live else None
    edge = dict(listed=live, members=[[15, 80]] if live else None, groups=groups,
                boot=BOOT, vmstat_pages=[600, 700])
    return dict(start_ns=i*100, end_ns=i*100+10, worker=worker, before=edge, after=deepcopy(edge),
                memory_stat_pages={g: [20, 30] if v else None for g, v in groups.items()})


class PhaseAccounting(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.journal = self.run/'phase-fences.jsonl'
        self.one, self.two = owner('a', 51), owner('b', 52)
        for arm, record in zip(('S1', 'S2'), (self.one, self.two)):
            folder = self.run/'comparison'/arm
            folder.mkdir(parents=True)
            (folder/'owner.json').write_text(json.dumps(record))
        self.samples = [sample(i, self.one if i in (2, 3) else self.two if i in (5, 6) else None)
                        for i in range(9)]

    def movement(self, index, group, reads, writes):
        for row in self.samples[index:]:
            for side in ('before', 'after'):
                row[side]['vmstat_pages'][0] += reads
                row[side]['vmstat_pages'][1] += writes
            for name, pair in row['memory_stat_pages'].items():
                if pair and (name == '/' or group == name or group.startswith(name + '/')):
                    pair[0] += reads
                    pair[1] += writes

    def save(self):
        self.journal.write_text(''.join(json.dumps(dict(at=i+1, phase=phase, sample=self.samples[i]))+'\n'
                                        for i, phase in enumerate(PHASES)))

    def test_accounting_excludes_overlapping_ancestors_and_keeps_drains(self):
        self.movement(1, TOP, 5, 0)
        self.movement(3, self.one['group'], 2, 0)
        self.movement(3, PEER, 0, 3)
        self.movement(6, TOP, 1, 0)
        self.save()
        result = analyze(self.run)
        for key, expected in (('global_pages', (8, 3)), ('top_level', (8, 3)),
                              ('live_worker', (2, 0)), ('live_rest', (1, 3))):
            block = result[key]
            self.assertEqual((block['observed_pswpin_pages'], block['observed_pswpout_pages']), expected)
            self.assertEqual(block['unknown_intervals'], 0)
        self.assertEqual(result['top_level']['intervals'], 8)
        self.assertEqual([(g['phase'], g['pswpin_pages'], g['pswpout_pages']) for g in result['gaps']],
                         [('drain', 5, 0), ('startup', 0, 0), ('graded', 2, 3), ('release', 0, 0),
                          ('startup', 0, 0), ('graded', 1, 0), ('release', 0, 0), ('restore', 0, 0)])
        self.assertEqual(result['live_worker']['intervals'], 2)
        for name in (USER, BOOT, self.one['unit'], 'screen', 'quiet_preflight'):
            self.assertNotIn(name, json.dumps(result))

    def test_top_level_classes_are_disjoint_and_directional(self):
        other = '/machine.slice'
        for sample in self.samples:
            for side in ('before', 'after'):
                sample[side]['groups'][other] = [7, 42]
            sample['memory_stat_pages'][other] = [20, 30]
        self.movement(3, TOP, 3, 5)
        self.movement(3, PEER, 2, 1)
        self.movement(3, other, 1, 4)
        self.save()
        gaps = analyze(self.run)['gaps']
        self.assertEqual(gaps[2]['top_level_pages'], dict(user=[2, 1], system=[3, 5], other=[1, 4]))
        self.assertEqual(gaps[7]['top_level_pages'], dict(user=[0, 0], system=[0, 0], other=[0, 0]))
        self.assertNotIn(other, json.dumps(gaps))

    def test_positive_host_pages_do_not_identify_a_class_when_directions_disagree(self):
        self.movement(8, TOP, 1, 0)
        pages = self.samples[8]['memory_stat_pages']
        for name in ('/', TOP):
            with self.subTest(name=name):
                pages[name] = [20, 31]
                self.save()
                gap = analyze(self.run)['gaps'][-1]
                self.assertEqual((gap['pswpin_pages'], gap['pswpout_pages']), (1, 0))
                self.assertIsNone(gap['top_level_pages'])
                pages[name] = [21, 30]

    def test_in_scan_and_late_reads_count_once_but_are_not_attributed(self):
        self.movement(3, TOP, 1, 0)
        self.samples[2]['after']['vmstat_pages'][0] += 1
        self.samples[-1]['after']['vmstat_pages'][0] += 4
        self.save()
        result = analyze(self.run)
        self.assertEqual(result['global_pages']['observed_pswpin_pages'], 5)
        self.assertEqual(result['in_scan']['observed_pswpin_pages'], 5)
        self.assertEqual(result['between_scans']['observed_pswpin_pages'], 0)
        self.assertEqual(result['top_level']['unknown_intervals'], 3)
        self.assertIsNone(result['gaps'][-1]['top_level_pages'])
        self.assertEqual(result['live_worker']['unknown_intervals'], 1)

    def test_lost_generation_or_lower_level_churn_does_not_spoil_top_cut(self):
        self.movement(3, self.one['group'], 1, 0)
        self.samples[3]['after']['members'][0][1] += 1
        self.samples[6]['before']['groups'][PEER][1] += 100
        self.save()
        result = analyze(self.run)
        self.assertEqual(result['top_level']['unknown_intervals'], 0)
        self.assertEqual(result['live_worker']['unknown_causes'], {'worker_generation': 1, 'churn': 1})
        self.assertIsNone(result['live_rest']['observed_pswpin_pages'])

    def test_incorrect_nested_totals_and_owner_inode_are_unknown(self):
        self.movement(3, PEER, 1, 0)
        self.samples[3]['memory_stat_pages'][APP][0] -= 1
        (self.run/'comparison/S2/owner.json').write_text(json.dumps(dict(self.two, inode=1000)))
        self.save()
        result = analyze(self.run)
        self.assertEqual(result['live_worker']['unknown_causes'], {'worker_generation': 1, 'unreconciled': 1})
        self.assertEqual(result['global_pages']['observed_pswpin_pages'], 1)

    def test_global_reset_missing_read_and_top_churn_preclude_complete_counts(self):
        self.samples[0]['before']['vmstat_pages'][0] += 3
        self.samples[-1]['after']['vmstat_pages'] = None
        self.samples[3]['before']['groups'][TOP][1] += 200
        self.save()
        result = analyze(self.run)
        self.assertEqual(result['global_pages']['unknown_intervals'], 2)
        self.assertEqual(result['top_level']['unknown_causes'], {'global_or_skew': 2, 'churn': 2})
        self.assertIsNone(result['gaps'][2]['top_level_pages'])
        self.assertEqual(result['live_worker']['unknown_intervals'], 1)

    def test_trial_requires_exact_binding_and_canonical_unit(self):
        row = self.samples[2]
        with self.assertRaises(Invalid):
            fences._validate(row)
        with self.assertRaises(Invalid):
            fences._validate(row, trial_group=self.two['group'])
        for letter in ('A', 'g', 'aa'):
            trial = owner(letter, 51)
            with self.subTest(letter=letter), self.assertRaises(Invalid):
                fences._validate(sample(2, trial), trial_group=trial['group'])

    def test_zero_duration_scan_is_invalid_and_reset_gap_is_not_zero(self):
        self.samples[2]['before']['vmstat_pages'][0] = 599
        self.save()
        self.assertEqual(analyze(self.run)['gaps'][1], dict(phase='startup', pswpin_pages=None,
                                                            pswpout_pages=None, top_level_pages=None))
        self.samples[2]['end_ns'] = self.samples[2]['start_ns']
        self.save()
        with self.assertRaises(Invalid):
            analyze(self.run)

    def test_missing_truncated_reordered_or_mismatched_sources(self):
        self.assertFalse(analyze(self.run)['available'])
        self.save()
        raw = self.journal.read_bytes()
        for altered in (raw[:-1], raw.rsplit(b'\n', 2)[0] + b'\n', raw.replace(b'S1-ready', b'S1-graded'),
                        raw.replace(self.one['unit'].encode(), self.two['unit'].encode()),
                        raw.replace(b'"at": 1,', b'"at": 1, "at": 1,')):
            self.journal.write_bytes(altered)
            with self.assertRaises(Invalid):
                analyze(self.run)
        self.save()
        (self.run/'comparison/S1/owner.json').unlink()
        self.assertFalse(analyze(self.run)['available'])
