"""CPU-only checks for the native adaptive witness writer."""
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent


class AdaptiveTraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        cls.binary = Path(build.name) / 'trace-fixture'
        cls.env = dict(PATH='/usr/bin:/bin', TMPDIR=build.name, CUDA_VISIBLE_DEVICES='')
        subprocess.run(['g++', '-std=c++20', '-Wall', '-Wextra', '-Werror', '-pthread',
                        HERE / 'test_deep256_adaptive_trace.cpp', '-o', cls.binary], env=cls.env, check=True)

    def capture(self, mode, existing=False):
        run = tempfile.TemporaryDirectory()
        self.addCleanup(run.cleanup)
        routes = Path(run.name) / 'routes.dump'
        if existing:
            routes.write_text('existing\n')
        proc = subprocess.run([self.binary, mode, routes], env=self.env, capture_output=True, timeout=5)
        events = routes.with_suffix('.dump.events')
        self.assertEqual(events.stat().st_mode & 0o777, 0o600)
        return proc, routes, events.read_text().splitlines()

    def test_exact_framing_and_joined_round(self):
        proc, routes, events = self.capture('ok')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(os.stat(routes).st_mode & 0o777, 0o600)
        self.assertEqual(len(routes.read_bytes().splitlines()), (8 + 24) * 40)
        words = [*range(9400), *([-1] * 840)]
        digest = 14695981039346656037
        for byte in struct.pack('<10240i', *words):
            digest = ((digest ^ byte) * 1099511628211) & ((1 << 64) - 1)
        self.assertEqual(events[0], 'INIT 1 40 256 9400 2 4 1060320051 1069547520 96 1')
        self.assertEqual([int(x) for x in events[1].split()[1:]], words)
        self.assertEqual([len(x.split()) for x in events[1:5]], [10241] * 4)
        self.assertEqual(events[5:12], [f'PRE {i} {digest}' for i in range(7)])
        self.assertEqual(events[12:17], ['REQUEST 0', 'DRAIN', f'PRE 7 {digest}', 'DEC 1 1', 'END 0 300 320 0 0'])
        pos = events.index('DEC 4 1')
        self.assertEqual(events[pos + 1:pos + 9], [
            'ROUND 4 18446744073709551615 3 2',
            'SWAP 9400 9217 9217 1078984704 2', 'SWAP 9401 9219 9219 1075838976 0',
            'SWAP 9402 9221 9221 1073741824 1',
            'END 3 300 320 0 2', 'REQUEST 4', 'DRAIN', 'APPLY 1 0 2',
        ])
        self.assertEqual(events[-1], 'END 23 300 320 0 0')

    def test_failed_or_mismatched_readback_never_emits_pre(self):
        for mode in ('readback_failed', 'readback_mismatch'):
            with self.subTest(mode=mode):
                proc, routes, events = self.capture(mode)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(events, ['ERROR residency_readback'])
                self.assertEqual(routes.stat().st_size, 0)

    def test_zero_and_lost_routes_never_pass_startup(self):
        for mode, reason in [('empty_routes', 'route_size'), ('lost_route', 'route_lines')]:
            with self.subTest(mode=mode):
                proc, _, events = self.capture(mode)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(events[-1], f'ERROR {reason}')
                self.assertFalse(any(x.startswith('REQUEST ') for x in events))

    def test_rejects_reuse_and_wrong_slot_before_publication(self):
        proc, _, events = self.capture('cached_request')
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(events[-1], 'ERROR unexpected_request')
        self.assertFalse(any(x.startswith('REQUEST ') for x in events))
        proc, _, events = self.capture('wrong_slot')
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(events[-2:], ['DEC 4 1', 'ERROR swap_retirement'])

    def test_existing_route_is_not_opened_for_append(self):
        proc, routes, events = self.capture('ok', existing=True)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(routes.read_text(), 'existing\n')
        self.assertEqual(events, ['ERROR open_routes'])


if __name__ == '__main__':
    unittest.main()
