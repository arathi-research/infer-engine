from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from panel import _case
from score import GIB, main, score


def arm(mode, seconds, misses=None):
    n, accepted = (None, None) if mode == 'plain' else (20, 10)
    ratio = 0.5 if n else None
    rows = []
    for i in range(4):
        turn, lane = divmod(i, 2)
        case = _case(173, turn, lane)
        digest = hashlib.sha256(json.dumps([turn, lane, case.prompt], separators=(',', ':')).encode())
        grade = (misses or {}).get(i, 'solved')
        rows.append(dict(round=turn, lane=lane, kind=case.kind, prompt_sha256=digest.hexdigest(),
                         answer_sha256='a'*64, wall_s=seconds * 0.4, grade=grade,
                         stop_type='limit' if grade == 'length' else 'word', truncated=False,
                         solved=grade == 'solved', useful=grade == 'solved', timings=dict(
                             prompt_n=100, predicted_n=48, cache_n=0, prompt_ms=250, predicted_ms=500,
                             prompt_per_second=400, predicted_per_second=96, draft_n=n,
                             draft_n_accepted=accepted, acceptance=ratio)))
    solves = sum(t['solved'] for t in rows)
    measurements = dict(clients=2, seed=173, rounds=2, tasks=rows, wave_wall_s=[seconds/2]*2,
                        wave_client_overlap=[dict(max_concurrent_calls=2, at_least_two_s=seconds*0.3)
                                             for _ in range(2)], wall_s=float(seconds), solves=solves,
                        useful=solves, tokens_predicted=192, tokens_per_second=192/seconds,
                        draft_reports=4 if n else 0, draft_n=80 if n else None,
                        draft_n_accepted=40 if n else None, acceptance=ratio)
    host = dict(pswpin=0, pswpout=0, oom_kill=0)
    resources = dict(samples=50, server_samples=45, memory_limit_bytes=23*GIB,
                     max_cgroup_swap_bytes=0, max_cgroup_peak_bytes=18*GIB,
                     max_cgroup_current_bytes=17*GIB, max_server_vmhwm_bytes=17*GIB,
                     max_server_vmrss_bytes=16*GIB, min_mem_available_bytes=9*GIB,
                     min_disk_free_bytes=32*GIB, host_start=host.copy(), host_delta=host.copy(),
                     worker_events=dict(host, max=0, oom=0, swap_max=0, swap_fail=0))
    return dict(target='glimmer', mode=mode, loading='auto', probe='panel', slots=2, threads=8, batch_threads=16,
                kv='q8_0', window=32768, seed=173, rounds=2, draft_max=16, timeout=600, ubatch=512,
                timing_valid=True, functional_only=False, elapsed_s=seconds+3, measurements=measurements, resources=resources)


class Bracket(unittest.TestCase):
    def setUp(self):
        self.a = arm('plain', 110)
        self.b = arm('ngram', 80)
        self.c = arm('plain', 100)

    def test_wave_wall_not_worker_sum_or_startup(self):
        result = score(self.a, self.b, self.c)
        self.assertTrue(result['screen_passed'])
        self.assertEqual(result['arms'][1]['solves_per_hour'], 180)
        self.assertAlmostEqual(result['gain_vs_faster'], 0.25)
        self.assertAlmostEqual(result['control_drift'], 0.10)
        self.assertEqual(result['arms'][1]['client_overlap_s'], [24, 24])

    def test_strict_gain_and_drift(self):
        for left, middle, right in ((106, 100, 105), (125, 80, 100), (130, 85, 100)):
            with self.subTest(left=left):
                result = score(arm('plain', left), arm('dflash', middle), arm('plain', right))
                self.assertTrue(result['valid'])
                self.assertFalse(result['screen_passed'])

    def test_tradeoff_not_hidden_by_equal_solve_count(self):
        a = arm('plain', 110, {1: 'format', 2: 'format'})
        c = arm('plain', 100, {0: 'format', 2: 'format'})
        result = score(a, arm('ngram', 50, {1: 'format', 2: 'length'}), c)
        self.assertEqual(result['lost_fixes'], 1)
        self.assertEqual(result['new_errors'], 2)
        self.assertFalse(result['screen_passed'])

    def test_diagnostics_cannot_be_relabelled_as_valid_timing(self):
        for i in range(3):
            receipts = [self.a.copy(), self.b.copy(), self.c.copy()]
            for flag in (True, 0, None):
                receipts[i]['functional_only'] = flag
                with self.subTest(arm=i, flag=flag), self.assertRaises(ValueError):
                    score(*receipts)
            del receipts[i]['functional_only']
            with self.subTest(arm=i, missing=True), self.assertRaises(ValueError):
                score(*receipts)

    def test_loading_must_be_explicit_valid_and_matched(self):
        for loading in ('mmap', 'dio'):
            with self.assertRaises(ValueError):
                score(self.a, self.b | {'loading': loading}, self.c)
            matched = [r | {'loading': loading} for r in (self.a, self.b, self.c)]
            self.assertEqual(score(*matched)['loading'], loading)
        with self.assertRaises(ValueError):
            score(*(r | {'loading': 'unknown'} for r in (self.a, self.b, self.c)))
        del self.c['loading']
        with self.assertRaises(ValueError):
            score(self.a, self.b, self.c)

    def test_smaller_batch_needs_fresh_matched_controls(self):
        smaller = self.b | {'mode': 'dflash', 'ubatch': 128}
        with self.assertRaises(ValueError):
            score(self.a, smaller, self.c)
        matched = [r | {'ubatch': 128} for r in (self.a, smaller, self.c)]
        self.assertTrue(score(*matched)['screen_passed'])
        with self.assertRaises(ValueError):
            score(*(r | {'ubatch': 0} for r in matched))
        del matched[-1]['ubatch']
        with self.assertRaises(ValueError):
            score(*matched)

    def test_no_drafts_or_reused_controls(self):
        for b in (arm('plain', 80) | {'mode': 'ngram'}, self.b | {'failure': 'timeout'},
                  self.b | {'timing_valid': False}, self.b | {'threads': 9}, self.b | {'window': 4096}):
            with self.assertRaises(ValueError):
                score(self.a, b, self.c)
        with self.assertRaises(ValueError):
            score(self.a, self.b, self.a)

    def test_corrupt_or_contaminated_control(self):
        for path, value in [
            (('resources', 'host_delta', 'pswpin'), 1),
            (('resources', 'worker_events', 'oom'), 1),
            (('resources', 'max_cgroup_swap_bytes'), 1),
            (('measurements', 'tasks', 1, 'lane'), 0),
            (('measurements', 'tasks', 2, 'prompt_sha256'), 'b'*64),
            (('measurements', 'tasks', 2, 'stop_type'), 'limit'),
            (('measurements', 'tasks', 2, 'truncated'), True),
            (('measurements', 'tasks', 3, 'wall_s'), float('nan')),
            (('measurements', 'wave_client_overlap', 0, 'at_least_two_s'), 0),
            (('measurements', 'wave_client_overlap', 0, 'at_least_two_s'), 1),
            (('measurements', 'solves'), 3), (('measurements', 'wall_s'), 50.0),
        ]:
            with self.subTest(path=path):
                obj = a = arm('plain', 110)
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                with self.assertRaises(ValueError):
                    score(a, self.b, self.c)

    def test_invalid_cli_never_prints_private_paths(self):
        with tempfile.TemporaryDirectory() as root:
            receipt = Path(root) / 'receipt.json'
            receipt.write_text('{"mode":"plain", "mode":"dflash"}')
            with patch('sys.argv', ['score.py'] + [str(receipt)]*3), redirect_stdout(StringIO()) as out:
                self.assertEqual(main(), 2)
            self.assertFalse(json.loads(out.getvalue())['valid'])
            self.assertNotIn(root, out.getvalue())
