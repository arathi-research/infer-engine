"""CPU-only checks of the pair-plane scale model. No CUDA compiler or device."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent

# Isolate the scale lookup from both projection algorithms: exactly one unit
# weight per row, opposite signs in the two halves of each activation block.
# Give every (token, block) a different exactly representable scale and poison
# the adjacent Q8_1 sum. The answer is the signed scale, with no rounding.
MARKERS = r'''
#include "native_ptx_oracle.hpp"
#include <cstdio>

int main() {
    using namespace q8scale;
    Inputs f(512);
    auto* w = f.weights.data() + GUARD;
    std::fill_n(w, f.weight_bytes(), 0);
    for (int r = 0; r < f.n; ++r) {
        const int b = r % 64;
        w[r*K + 32*b + (r/64)*4] = 1;
        put16(w + f.quant_bytes() + 2*(r*64 + b), 0x3c00);
    }
    for (int i = 0; i < 6*64; ++i) {
        auto* x = f.activations.data() + GUARD + i*36;
        put16(x, 0x3c00 + i);
        put16(x + 2, 0x7bff);
        std::fill_n(x + 4, 16, 255);
        std::fill_n(x + 20, 16, 1);
    }
    Frame out(f.cells(), 0x5a);
    native_ptx::mirror(f, out);
    if (!out.guards() || !f.guards()) return 1;
    return std::fwrite(out.data(), 4, out.cells, stdout) == out.cells ? 0 : 1;
}
'''


class Ptx(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.env = dict(PATH='/usr/bin:/bin', TMPDIR=tmp.name, CUDA_VISIBLE_DEVICES='')
        cls.host = Path(tmp.name) / 'host'
        cls.markers = Path(tmp.name) / 'markers'
        flags = ['g++', '-std=c++20', '-O2', '-ffp-contract=off', '-fno-fast-math',
                 '-Wall', '-Wextra', '-Werror', '-x', 'c++', '-I', HERE]
        subprocess.run([*flags, '-DNATIVE_PTX_HOST_ONLY', HERE / 'native_ptx_probe.cu', '-o', cls.host],
                       env=cls.env, check=True, timeout=30)
        subprocess.run([*flags, '-', '-o', cls.markers], input=MARKERS.encode(),
                       env=cls.env, check=True, timeout=30)

    def test_scale_planes_and_ignored_sum(self):
        raw = subprocess.check_output([self.markers], env=self.env, timeout=5)
        expected = b''.join(struct.pack('=f', (-1 if r < 256 else 1) * (1 + (64*t + r%64)/1024))
                            for t in range(6) for r in range(512))
        self.assertEqual(raw, expected)

    def test_full_host_parity_and_grid_stride(self):
        report = json.loads(subprocess.check_output([self.host, '--host'], env=self.env, timeout=10))
        self.assertEqual(report['mode'], 'host')
        self.assertIs(report['exact'], True)
        self.assertEqual(report['poisons'], [0x5a, 0xa5])
        self.assertEqual((report['k'], report['t'], report['threads'], report['shared_bytes']),
                         (2048, 6, 256, 13824))
        self.assertEqual([(s['n'], s['grid'], s['output_cells'], s['checks']) for s in report['shapes']],
                         [(512, 64, 3072, 2), (8192, 492, 49152, 2)])


if __name__ == '__main__':
    unittest.main()
