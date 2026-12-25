import json
from pathlib import Path
import tempfile
import unittest

import deep256_traces as traces


class TraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.arm = Path(tmp.name) / 'campaign-123' / '001-control'
        self.arm.mkdir(parents=True)
        self.stop = dict(stopped=1, owner=dict(invocation='generation'))
        self.clean = [dict(count=i, drained=True, gpu=[], sockets=[],
                           unit=dict(ActiveState='inactive', ControlGroup=''),
                           memory=dict(mem_available_bytes=53 << 30), paging=dict(violations=[]))
                      for i in range(1, 11)]

    def seal(self, name, data):
        path = self.arm / name
        path.write_text(json.dumps(data))
        path.chmod(0o400)

    def lines(self, name, rows):
        (self.arm / name).write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def test_requires_contiguous_release_and_safety(self):
        self.lines('release.jsonl', [self.stop, *self.clean])
        self.assertFalse(traces.released(self.arm))
        self.seal('safety.json', dict(error=None))
        self.lines('release.jsonl', [self.stop, *self.clean[:-1]])
        self.assertFalse(traces.released(self.arm))
        self.clean[3]['gpu'] = [15]
        self.lines('release.jsonl', [self.stop, *self.clean])
        self.assertFalse(traces.released(self.arm))
        self.clean[3]['gpu'] = []
        self.lines('release.jsonl', [self.stop, *self.clean])
        self.assertTrue(traces.released(self.arm))

    def test_adjacent_pid_and_thread_deltas_only(self):
        def row(t, pid, ticks, threads):
            cpu = dict(pid=pid, ticks=ticks, threads=threads, read=ticks * 10, written=0,
                       major=0, minor=ticks, rss_kib=dict(VmRSS=50))
            return dict(monotonic=t, at=t + 100, device='75, 1200, 9000, 222.5, 65', cpu=[cpu],
                        mem_available_bytes=10 << 30, gpu_free_mib=1699)
        rows = [row(0, 5, 200, {'5': 150}), row(1, 5, 230, {'5': 170, '7': 10}),
                row(2, 8, 900, {'8': 900}), row(3, 8, 910, {'8': 910})]
        self.lines('resources.jsonl', rows[:1])
        one = traces.resource_summary(self.arm, [])['whole_arm']
        self.assertIsNone(one['cpu'])
        self.assertIsNone(one['device_sample_mean'])
        self.lines('resources.jsonl', rows)
        whole = traces.resource_summary(self.arm, [])['whole_arm']
        self.assertEqual(whole['cpu']['ticks'], 40)
        self.assertEqual(whole['cpu']['read_bytes'], 400)
        self.assertEqual([x['ticks'] for x in whole['cpu']['hot_threads']], [20, 10])
        self.assertEqual(whole['device_sample_mean']['power_w'], 222.5)

    def test_weighted_cache_and_draft_rates_exclude_conflicts(self):
        def row(n, cached, accepted, proposed):
            return dict(prompt_tokens=n, cached_tokens=cached, completion_tokens=8, finish='stop',
                        wall_s=1, ttft_s=.5, timings=dict(prompt_n=n-cached, cache_n=cached,
                        predicted_n=8, draft_n=proposed, draft_n_accepted=accepted))
        rows = [row(100, 90, 2, 2), row(300, 10, 1, 8), row(100, 0, 0, 0), row(40, 0, 0, 1)]
        rows[-1]['timings']['cache_n'] = 10
        stats = traces.request_summary(rows)
        self.assertEqual(stats['unknown_cache_requests'], 1)
        self.assertEqual(stats['cold']['requests'], 1)
        self.assertIsNone(stats['cold']['draft_acceptance'])
        self.assertEqual(stats['warm']['cache_fraction'], .25)
        self.assertEqual(stats['warm']['draft_acceptance'], .3)

    def test_nested_wait_and_cumulative_commit_timings(self):
        log = self.arm / 'engine.log'
        log.write_text(
            'strata decode timing: 1 windows, avg T 3.00, 2.00 tokens/window, 10.00 ms/window = '
            'adapt wait 0.00 + verify 8.00 (GPU-reach wait 6.00 + per-layer host 1.00) + draft 2.00\n'
            'strata decode timing: 3 windows, avg T 3.00, 3.00 tokens/window, 14.00 ms/window = '
            'adapt wait 0.00 + verify 12.00 (GPU-reach wait 10.00 + per-layer host 1.00) + draft 2.00\n'
            'strata verify: commit graph 0.120 ms GPU on average over 300 commits\n'
            'strata verify: commit graph 0.111 ms GPU on average over 600 commits\n')
        summary = traces.engine_summary(log)
        self.assertEqual(summary['decode']['within_verify_ms_per_window']['GPU-reach wait'], 9)
        self.assertEqual(summary['decode']['stage_ms_per_window']['verify'], 11)
        self.assertEqual(summary['decode']['committed_tokens_per_window'], 2.75)
        self.assertEqual(summary['commit'], dict(commits=600, gpu_ms_per_commit=.111))

    def test_missing_result_is_unscored_not_valid(self):
        self.seal('safety.json', dict(error=None, gpu_free_min_mib=2000, mem_available_min=9 << 30))
        self.seal('config.json', dict(profile=False))
        self.lines('release.jsonl', [self.stop, *self.clean])
        (self.arm / 'engine.log').write_text(
            'private_key_DO_NOT_COPY\nstrata serve: decode expert cache hit rate: 99.0% (99 hits / 100 lookups)\n'
            'strata serve: decode expert cache hit rate: 50.0% (1 hits / 2 lookups)\n')
        report = traces.reduce_arm(self.arm)
        self.assertEqual(report['status'], 'no_result')
        self.assertEqual(report['engine_including_warmups']['expert_misses'], 2)
        self.assertNotIn('DO_NOT_COPY', json.dumps(report))


if __name__ == '__main__':
    unittest.main()
