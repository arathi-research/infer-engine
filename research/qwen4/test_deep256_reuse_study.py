from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from deep256_panel import Invalid
import deep256_reuse_study as study
from test_deep256_route_boundaries import _cycle, _receipt

LLC = 33 << 20
SIZE = study.down.DOWN_BYTES


def frames():
    cases = dict(early=2, late=0, warm=95, rotating=0)
    selection = {k: dict(jobs=study.SIZES[k], recent=n) for k, n in cases.items()}
    rows = []
    for timed in (False, True):
        for core, kind in ((0, 'P'), (16, 'E')):
            row = dict(core=core, kind=kind, llc_bytes=LLC, checked_rows=320*2048,
                       nonzero_matrices=320, synthetic_rows=128, parity=True)
            for k, n in cases.items():
                row[k] = dict(recent=n, samples=[[11, 10.1, 10, 10, 10, 10.2, 11] for _ in range(17)] if timed else [])
            rows.append(row)
    return rows, {'summary': dict(unique=320, cases=selection)}


class Recent(unittest.TestCase):
    def test_middle_uses_previous_two_occurrences_never_across_boundaries(self):
        jobs = [(i, False) for i in (0, 0, 1, 0, 0, 1, 0, 0, 2)]
        jobs[6] = (0, True)
        selected = study._middle(jobs, 6)
        self.assertEqual(selected, [(0, True), (1, False), (0, False), (0, False), (1, False), (0, True)])
        self.assertEqual(study._counts(selected), dict(jobs=6, unique=2, recent=2))
        with self.assertRaises(Invalid):
            study._middle(jobs, 10)

    def test_split_group_order_and_intervening_wider_miss(self):
        # Only layer zero misses. Both halves of a 12-wide window visit
        # expert 7 once, then expert 1 twice, flushing the two-job history.
        lines = (_cycle(1, 0)+_cycle(12, 0)+_cycle(1, 0)).splitlines(keepends=True)
        for i in (0, 120):
            lines[i] = lines[i].replace(b'8 0 |', b'8 1 |').replace(b'7:1:1', b'7:1:0')
        for i in (40, 41):
            lines[i] = b'0 6 10 2 | 7:1:0 1:2:0 2:6:1 3:6:1 4:6:1 5:6:1 6:6:1 0:6:1 8:5:1 9:4:1\n'
        expected = dict(groups=160, jobs=1284, cpu_groups=4, cpu_jobs=6, cpu_rows=8, rows=4480)
        off = 1234 + 7*SIZE
        result = study._writer(BytesIO(b''.join(lines)), _receipt((1, 12, 1)), expected, [1234]*40)
        self.assertEqual(result, [(off, True), (off, False), (off, True), (off, True)])
        with self.assertRaises(Invalid):
            study._writer(BytesIO(b''.join(lines)), _receipt((1, 12, 1)), dict(expected, cpu_rows=7), [1234]*40)

    def test_two_strata_and_no_cross_writer_leak(self):
        block = _cycle(1, 1)
        stream = BytesIO(b'prefix' + block*22 + b'tool')
        panel = dict(route_offsets=[0, *[6+len(block)*i for i in range(23)], len(stream.getvalue())],
                     cases=[_receipt((1,))]*22)
        expected = [dict(groups=40, jobs=320, cpu_groups=40, cpu_jobs=40, cpu_rows=40, rows=320)]*24
        bases = [4321+256*i*SIZE for i in range(40)]
        raw, summary = study.schedule(stream, panel, expected, bases)
        rows = [tuple(map(int, line.split())) for line in raw.splitlines()]
        self.assertEqual(rows[0], (bases[24], 1))
        self.assertEqual(rows[16], (bases[0], 1))
        self.assertEqual(rows[192], (bases[24], 1))
        self.assertEqual(rows[-1], (bases[0]+95*SIZE, 0))
        self.assertEqual(summary['strata']['late'], dict(jobs=240, unique=40, recent=0))
        self.assertEqual(summary['unique'], 135)
        self.assertEqual(stream.read(), b'tool')
        panel['route_offsets'][20] -= 1
        with self.assertRaises(Invalid):
            study.schedule(stream, panel, expected, bases)

    def test_selected_pack_ranges_only(self):
        with tempfile.TemporaryDirectory() as name:
            pack, plan = Path(name)/'pack', Path(name)/'offsets'
            pack.write_bytes(bytes(3*SIZE))
            plan.write_text(f'{2*SIZE} 1\n0 0\n0 0\n')
            digest = study._weights(pack, plan)
            with pack.open('r+b') as out:
                out.seek(SIZE)
                out.write(b'1')
            self.assertEqual(study._weights(pack, plan), digest)
            with pack.open('r+b') as out:
                out.seek(2*SIZE)
                out.write(b'1')
            self.assertNotEqual(study._weights(pack, plan), digest)
            plan.write_text(f'{2*SIZE+1} 1\n')
            with self.assertRaises(Invalid):
                study._weights(pack, plan)

    def test_each_stratum_and_secondary_control_can_reject(self):
        rows, manifest = frames()
        for r in rows[2]['warm']['samples']:
            r[2] = r[4] = 9
        self.assertTrue(study.score(rows, LLC, manifest)['passed'])
        for r in rows[2]['early']['samples']:
            r[0] = 12.5  # drift larger than the apparent benefit
        for r in rows[2]['late']['samples'][:8]:
            r[0] = r[6] = 9.5  # fast median, uncertain lower bound
        for r in rows[3]['warm']['samples']:
            r[5] = 9.6
        for r in rows[3]['rotating']['samples']:
            r[4] = 9.6
        self.assertEqual(study.score(rows, LLC, manifest)['failures'],
                         ['P_early:stock', 'P_late:stock', 'E_warm:generic', 'E_rotating:unconditional'])

    def test_incomplete_or_wrong_dispatch_cannot_be_scored(self):
        for mutate in (lambda rows: rows.pop(), lambda rows: rows[0].update(parity=1),
                       lambda rows: rows[2]['early'].update(recent=0),
                       lambda rows: rows[3]['late']['samples'].pop(),
                       lambda rows: rows[3]['warm']['samples'][0].pop(),
                       lambda rows: rows[2]['rotating']['samples'][1].__setitem__(3, float('nan'))):
            rows, manifest = frames()
            mutate(rows)
            with self.assertRaises(Invalid):
                study.score(rows, LLC, manifest)
