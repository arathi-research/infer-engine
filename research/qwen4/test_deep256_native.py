"""Host-only epoch 31 gate: execute CPU controls, compile but never link the CUDA adapter."""
import subprocess
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
STRATA = Path.home() / 'dev/Strata'
PIN = 'fcb3e827746e5fafd93d7e6e99b90a1c5a849432'
CUDA = Path.home() / 'app/deps/usr/local/cuda-12.8/include'


class NativeReplayTest(unittest.TestCase):
    def test_checkpoint_and_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Keep ambient include paths and Git overrides out of the pinned build.
            env = dict(PATH='/usr/bin:/bin', TMPDIR=tmp, CUDA_VISIBLE_DEVICES='')

            def run(*args):
                subprocess.run(args, cwd=tmp, env=env, check=True)

            archive = Path(tmp) / 'headers.tar'
            run('git', '--no-replace-objects', '-C', STRATA, 'archive', '--output', archive,
                PIN, 'engine/include')
            run('tar', '-xf', archive)
            # Match Strata's 35B-A3B build instead of its default Flash-Next geometry.
            geometry = Path(tmp) / 'generated/strata/core/geometry_selected.hpp'
            geometry.parent.mkdir(parents=True)
            selected = Path(tmp) / 'engine/include/strata/core/geometries/q4_lite.hpp'
            geometry.write_text(f'#pragma once\n#include "{selected}"\n')
            cxx = ['g++', '-std=c++20', '-Wall', '-Wextra', '-Werror',
                   '-Igenerated', '-isystem', 'engine/include']
            run(*cxx, HERE / 'test_deep256_checkpoint.cpp', HERE / 'deep256_checkpoint.cpp',
                '-o', 'checkpoint')
            run('./checkpoint')

            self.assertTrue((CUDA / 'cuda_runtime.h').is_file(), f'Missing CUDA headers: {CUDA}')
            run(*cxx, '-isystem', CUDA, '-c', HERE / 'deep256_native.cpp', '-o', 'native.o')


if __name__ == '__main__':
    unittest.main()
