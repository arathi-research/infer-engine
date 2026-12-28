from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from deep256_panel import Invalid
import deep256_pool_study as study
from test_deep256_route_boundaries import _cycle, _receipt

LLC = 33 << 20


def fixture():
    summary = {}
    rows = []
    for measure in (False, True):
        cases = {}
        for name, calls in study.CALLS.items():
            width = 1 if name in study.PRIMARY else int(name[-1])
            singles = calls if width == 1 else 0
            summary[name] = dict(calls=calls, jobs=calls, tokens=width*calls, singletons=singles)
            timing = [100, 92, 85, 94, 101] if name in study.PRIMARY else [100]*5
            cases[name] = dict(calls=calls, jobs=calls, tokens=calls*width, fixed_rows=singles*2048,
                               wide_rows=(width*calls-singles)*2048,
                               recent_rows=[singles*1024, singles*1024, 0],
                               samples=[timing.copy() for _ in range(17)] if measure else [])
        rows.append(dict(workers=13, placement=list(range(0, 28, 2)), synthetic_rows=128, parity=True, cases=cases))
    return rows, {'summary': {'cases': summary}}


class Pool(unittest.TestCase):
    def test_writer_keeps_cooccurrence_after_leading_hit_and_split12_order(self):
        lines = (_cycle(1, 0)+_cycle(12, 0)).splitlines(keepends=True)
        lines[40] = b'0 6 10 2 | 3:6:1 7:1:0 1:2:0 2:6:1 4:6:1 5:6:1 6:6:1 0:6:1 8:5:1 9:4:1\n'
        lines[41] = lines[41].replace(b'8 0 |', b'8 1 |').replace(b'2:6:1', b'2:6:0')
        counts = dict(groups=120, jobs=962, cpu_groups=2, cpu_jobs=3, rows=4160, cpu_rows=9)
        stream = BytesIO(b''.join(lines))
        self.assertEqual(study._writer(stream, _receipt((1, 12)), counts),
                         [([((0, 7), 1), ((0, 1), 2)], True), ([((0, 2), 6)], False)])
        stream.seek(0)
        with self.assertRaises(Invalid):
            study._writer(stream, _receipt((1, 12)), dict(counts, cpu_rows=8))

    def test_independent_writer_boundaries_and_true_expert_ranges(self):
        block = _cycle(1, 1)
        panel = dict(route_offsets=[0, *[3+i*len(block) for i in range(23)], 5+22*len(block)],
                     cases=[_receipt((1,))]*22)
        observed = [dict(groups=40, jobs=320, cpu_groups=40, cpu_jobs=40, cpu_rows=40, rows=320)]*24
        layers = [(1+i*3, 2+i*3, 3+i*3) for i in range(40)]
        stream = BytesIO(b'pre'+22*block+b'zz')
        raw, counts = study.schedule(stream, panel, observed, layers)
        magic, *lines = raw.decode().splitlines()
        self.assertEqual(magic, 'POOL1 71')
        self.assertEqual(lines[0], '49 50 51')  # 256 skipped calls: layer 16
        self.assertEqual(lines[40], '557057 557058 589827')  # layer 0, expert 1
        cases = [list(map(int, row.split())) for row in lines[71:]]
        self.assertEqual([i for i, row in enumerate(cases[:128]) if row[0]], [0, 24, 64, 104])
        self.assertEqual(cases[128], [1, 1, 0, 1])  # same expert, new stratum
        self.assertEqual(counts['cases']['warm8']['tokens'], 256)
        self.assertEqual(len({r[2] for r in cases[-32:]}), 32)
        self.assertEqual(stream.read(), b'zz')
        panel['route_offsets'][18] -= 1
        stream.seek(0)
        with self.assertRaises(Invalid):
            study.schedule(stream, panel, observed, layers)

    def test_overlap_truncation_and_selected_weight_change(self):
        with tempfile.TemporaryDirectory() as d:
            pack, plan = Path(d)/'data', Path(d)/'schedule'
            n = sum(study.SIZES)
            with pack.open('wb') as f:
                f.truncate(32*n)
            lines = [f'{i*n} {i*n+study.SIZES[0]} {i*n+sum(study.SIZES[:2])}\n' for i in range(32)]
            plan.write_text('POOL1 32\n'+''.join(lines))
            before = study._matrices(pack, plan)
            with pack.open('r+b') as f:
                f.seek(32*n-1)
                f.write(b'X')
            self.assertNotEqual(before, study._matrices(pack, plan))
            with pack.open('r+b') as f:
                f.truncate(32*n-1)
            with self.assertRaises(Invalid):
                study._matrices(pack, plan)
            plan.write_text('POOL1 32\n'+32*lines[0])
            with self.assertRaises(Invalid):
                study._matrices(pack, plan)

    def test_prefer_fixed_unless_recent_also_beats_both_fixed_flanks(self):
        rows, manifest = fixture()
        result = study.score(rows, LLC, manifest)
        self.assertEqual(result['selection'], 'recent')
        self.assertEqual(result['comparisons']['early']['fixed']['ns_per_call'], [100, 93, 101])
        for r in rows[1]['cases']['late']['samples']:
            r[2] = 90
        self.assertEqual(study.score(rows, LLC, manifest)['selection'], 'fixed')
        for r in rows[1]['cases']['rotating7']['samples']:
            r[1] = r[3] = 103.1
        self.assertEqual(study.score(rows, LLC, manifest)['selection'], 'recent')
        for r in rows[1]['cases']['warm1']['samples']:
            r[2] = 103.1
        self.assertEqual(study.score(rows, LLC, manifest)['selection'], 'stock')

    def test_uncertainty_or_excessive_drift_rejects_fast_median(self):
        rows, manifest = fixture()
        for r in rows[1]['cases']['early']['samples'][:8]:
            r[1] = r[3] = 102
        for r in rows[1]['cases']['late']['samples']:
            r[0] = 130
        result = study.score(rows, LLC, manifest)
        self.assertEqual(result['selection'], 'stock')
        self.assertEqual(result['failures']['fixed'], ['early', 'late'])
        self.assertEqual(result['failures']['recent'], ['late'])

    def test_incomplete_or_corrupted_frames_never_score(self):
        for mutate in (lambda r: r.pop(), lambda r: r.reverse(), lambda r: r[0].update(parity=1),
                       lambda r: r[0]['placement'].reverse(), lambda r: r[0]['placement'].__setitem__(1, 0),
                       lambda r: r[1]['cases'].pop('rotating8'),
                       lambda r: r[1]['cases']['late']['samples'].pop(),
                       lambda r: r[1]['cases']['early']['samples'][0].pop(),
                       lambda r: r[1]['cases']['warm4']['samples'][4].__setitem__(2, float('nan')),
                       lambda r: r[1]['cases']['late'].update(wide_rows=False),
                       lambda r: r[1]['cases']['warm1'].update(recent_rows=[65536, 0, 0]),
                       lambda r: r[1]['cases']['early'].update(recent_rows=[0, 1, 2])):
            rows, manifest = fixture()
            mutate(rows)
            with self.assertRaises(Invalid):
                study.score(rows, LLC, manifest)
