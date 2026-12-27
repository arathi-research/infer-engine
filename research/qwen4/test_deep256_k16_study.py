import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import deep256_k16_study as study
from deep256_panel import Invalid


class K16(unittest.TestCase):
    def test_fragment_extremes_partial_tile_and_xor_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'proof'
            subprocess.run(['g++', *study.HOST_FLAGS, study.HOST, '-o', exe], check=True, timeout=30)
            result = study.coverage(subprocess.check_output([exe], timeout=10))
        self.assertEqual(result['padded_zero_dots'], 58368)
        for field in ('k32_counterexample', 'gguf_layout_mismatch'):
            with self.assertRaises(Invalid):
                study.coverage(json.dumps(dict(result, **{field: False})))

    def test_unsigned_mma_wrong_k_and_spills_fail_closed(self):
        row = dict(symbol=study.STEM, IMMA=1, LDG=1, dp4a=0, STACK=0, LOCAL=0, LDL=0, STL=0, SHARED=0, LDS=0, STS=0)
        def fixture(op):
            return [f'/*{i:04x}*/ {name} R0, R2, R4, RZ ;' for i, name in
                    enumerate([op, 'FMUL.FTZ', 'FFMA.FTZ', 'FADD.FTZ', 'STG.E'])]
        good = fixture('IMMA.16816.S8.S8')
        self.assertEqual(study.machine(good, row)['IMMA.16816.S8.S8'], 1)
        for other in ('IMMA.16832.S8.S8', 'IMMA.16816.U8.S8', 'IMMA.16816.S8.U8', 'HMMA.16816.F32'):
            with self.assertRaises(Invalid):
                study.machine(fixture(other), row)
        for field in ('STACK', 'LOCAL', 'LDL', 'STL', 'STS'):
            with self.assertRaises(Invalid):
                study.machine(good, dict(row, **{field: 1}))

    def test_grid_clamp_and_width_specific_launch(self):
        shapes = [dict(k=k, n=n, count=1, format=f) for k, n, f in (
            (512, 2048, 'Q8_0'), (2048, 512, 'Q8_0'), (2048, 8192, 'Q8_0'), (2048, 8192, 'Q5_K'))]
        result = study.envelope(shapes, 45, 80)
        self.assertEqual([(r['stock_warps'], r['k16_warps']) for r in result['grids']], [(512, 32), (3936, 512)])
        with self.assertRaises(Invalid):
            study.envelope(shapes[:1], 45, 80)
