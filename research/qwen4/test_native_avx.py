"""Untimed IQ4_XS grouped-row checks. Never request the benchmark mode."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent

# A single active byte isolates each of the 64 packed scales. The low
# nibble is code 0 (-127), the high nibble code 15 (+113). Test both
# -128 and 127 against each sign without sharing a decode routine.
MARKERS = r'''
#define NATIVE_AVX_NO_MAIN
#include "native_avx_probe.cpp"
#include <cstdio>

int main() {
    std::uint8_t row[1088 + 2176]{};
    for (int b = 0; b < 8; ++b) {
        auto* p = row + 136*b;
        p[1] = 0x3c;  // d = 1
        p[2] = p[3] = 0xe4 ^ ((b/2) * 0x55);
        for (int j = 0; j < 4; ++j) p[4+j] = 0x10 + j*0x22 + (b%2)*0x88;
        for (int j = 0; j < 128; ++j) p[8+j] = 0xf0;
    }
    for (int g = 0; g < 64; ++g) {
        native_avx::Q8 a[4][8]{};
        const native_avx::Q8* y[] = {a[0], a[1], a[2], a[3]};
        float ref[4];
        for (int t = 0; t < 4; ++t) {
            auto& block = a[t][g/8];
            block.d = 1;
            block.qs[32*(g%8) + (t/2)*31] = t%2 ? 127 : -128;
            ref[t] = native_avx::reference(row, y[t]);
        }
#if NATIVE_AVX_X86
        if (native_avx::supported()) {
            for (auto run : {iq4_stock_t4, iq4_expand_t4, iq4_stock_t2, iq4_expand_t2}) {
                float out[4] = {0, 0, 1, 1};
                run(row, y, out);
                const int width = (run == iq4_stock_t2 || run == iq4_expand_t2) ? 2 : 4;
                for (int t = 0; t < 4; ++t)
                    if (out[t] != (t < width ? ref[t] : 1.f)) return 1;
            }
        }
#endif
        if (std::fwrite(ref, sizeof(float), 4, stdout) != 4) return 1;
    }
}
'''


class Avx(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.env = dict(PATH='/usr/bin:/bin', TMPDIR=tmp.name, CUDA_VISIBLE_DEVICES='')
        cls.probe = Path(tmp.name) / 'probe'
        cls.markers = Path(tmp.name) / 'markers'
        flags = ['g++', '-std=c++20', '-O3', '-ffp-contract=off', '-fno-fast-math',
                 '-Wall', '-Wextra', '-Werror', '-I', HERE]
        subprocess.run([*flags, HERE / 'native_avx_probe.cpp', '-o', cls.probe],
                       env=cls.env, check=True, timeout=30)
        subprocess.run([*flags, '-x', 'c++', '-', '-o', cls.markers], input=MARKERS.encode(),
                       env=cls.env, check=True, timeout=30)

    def test_all_subscales_and_sign_folding(self):
        raw = subprocess.check_output([self.markers], env=self.env, timeout=5)
        scales = [16*((g % 4) ^ (g // 16)) + g % 16 - 32 for g in range(64)]
        # VPSIGNB negation of -128 wraps to -128, not +128.
        products = (127 * -128, 127 * -127, 113 * -128, 113 * 127)
        self.assertEqual(raw, b''.join(struct.pack('=f', s*p) for s in scales for p in products))

    def test_scalar_and_guarded_simd(self):
        for mode in ('scalar', 'check'):
            with self.subTest(mode=mode):
                p = subprocess.run([self.probe, '--' + mode], env=self.env, stdout=subprocess.PIPE, timeout=5)
                report = json.loads(p.stdout)
                if mode == 'check' and p.returncode == 77:
                    self.assertIs(report['ok'], False)
                    self.assertIs(report['simd'], False)
                    self.assertEqual((report['t4'], report['t2']), (0, 0))
                    self.skipTest('AVX2/FMA/F16C/AVX-VNNI unavailable')
                self.assertEqual(p.returncode, 0)
                self.assertEqual(report['mode'], mode)
                self.assertIs(report['ok'], True)
                self.assertIs(report['simd'], mode == 'check')
                self.assertEqual((report['k'], report['rows'], report['t4'], report['t2']),
                                 (2048, 64, 256, 128))


if __name__ == '__main__':
    unittest.main()
