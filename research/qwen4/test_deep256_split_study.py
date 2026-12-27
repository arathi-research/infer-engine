import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from deep256_panel import Invalid
import deep256_split_study as study


def kernels():
    a = dict(REG=64, STACK=0, LOCAL=0, SHARED=2048, LDL=0, STL=0, LDS=4, STS=1,
             IMMA=8, LDG=16, dp4a=0, symbol=study.SYMBOLS['producer'])
    b = dict(a, REG=20, SHARED=0, LDS=0, STS=0, IMMA=0, LDG=4, symbol=study.SYMBOLS['join'])
    return dict(producer=a, join=b)


def instructions():
    for key, body in [('producer', ['IMMA.16816.S8.S8']*8 + ['FFMA.FTZ', 'FMUL.FTZ']*32 +
                       ['FADD.FTZ']*16 + ['BAR.SYNC', 'STG.E']), ('join', ['FADD.FTZ']*3 + ['STG.E'])]:
        yield f'.section .text.{study.SYMBOLS[key]}, "ax", @progbits\n'
        for i, op in enumerate(body):
            yield f'/*{i:04x}*/ {op} R0, R2, R4, RZ ;\n'


class Split(unittest.TestCase):
    def test_fragment_and_split_ownership_across_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'proof'
            subprocess.run(['g++', *study.k16.HOST_FLAGS, study.HOST, '-o', exe], check=True, timeout=30)
            result = study.coverage(subprocess.check_output([exe], timeout=10))
        self.assertEqual(result['padded_zero_dots'], 114688)
        for field in ('single_write_partials', 'single_write_outputs', 'wrong_join_rejected', 'tail_13_cases'):
            with self.assertRaises(Invalid):
                study.coverage(json.dumps(dict(result, **{field: result[field]-1})))

    def test_exposed_warps_scratch_and_residency_cliff(self):
        shapes = [dict(format='Q8_0', k=2048, n=n, count=1) for n in (512, 8192)]
        rows = kernels()
        report = study.envelope(shapes, 45, 62, rows)
        self.assertTrue(report['enough_parallelism'])
        small, large = report['grids']
        self.assertEqual([small[k] for k in ('stock_warps', 'k16_warps', 'producer_ctas', 'producer_warps',
                                              'join_ctas', 'scratch_bytes')], [512, 32, 128, 512, 24, 49152])
        self.assertEqual((large['stock_warps'], large['intermediate_bytes']), (3936, 1572864))
        rows['producer']['REG'] = 128
        self.assertEqual(study.bound(rows['producer']), 16)
        rows['producer']['REG'] += 1
        self.assertFalse(study.envelope(shapes, 45, 62, rows)['enough_parallelism'])
        with self.assertRaises(Invalid):
            study.envelope(shapes[1:], 45, 62, rows)

    def test_wrong_signedness_or_changed_join_is_not_eligible(self):
        self.assertFalse(study.machine(instructions(), kernels())['failures'])
        for old, new, reason in [('IMMA.16816.S8.S8', 'IMMA.16816.S8.U8', 'producer:arithmetic'),
                                 ('BAR.SYNC', 'NOP', 'producer:subtree_exchange'),
                                 ('FADD.FTZ', 'FADD', 'join:tree')]:
            lines = [line.replace(old, new) for line in instructions()]
            self.assertIn(reason, study.machine(lines, kernels())['failures'])
        atomic = [*instructions(), '/*00a0*/ ATOM.E R0, R1 ;']
        self.assertIn('join:atomic', study.machine(atomic, kernels())['failures'])
        for key in ('producer', 'join'):
            rows = kernels()
            rows[key]['STL'] = 1
            self.assertIn(key+':local', study.machine(instructions(), rows)['failures'])
        with self.assertRaises(Invalid):
            study.machine([*instructions(), *instructions()], kernels())
