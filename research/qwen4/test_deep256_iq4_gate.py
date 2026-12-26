import unittest

import deep256_iq4_gate as gate
from deep256_panel import Invalid


class IQ4Gate(unittest.TestCase):
    def test_device_must_beat_faster_control_and_match_exactly(self):
        data = dict(sm=86, stock_and_candidate_exact_vs_scalar=True, selectors_per_half=65536,
                    mixed_words=1000000, mt19937_seed=57, words_per_thread=4, threads_per_launch=262144,
                    warmup_launches_per_kernel=32, brackets=12, launches_per_sample=128,
                    a1_ms=[1.28]*12, b_ms=[1.216]*12, a2_ms=[1.6]*12)
        self.assertEqual(gate.device(data), dict(median_us=[10, 9.5, 12.5], wins=12, passed=True))
        self.assertFalse(gate.device(dict(data, b_ms=[1.22]*12))['passed'])
        for change in (dict(stock_and_candidate_exact_vs_scalar=False), dict(b_ms=[1.]*11),
                       dict(a2_ms=[float('nan')]+[1.]*11)):
            with self.assertRaises(Invalid):
                gate.device(dict(data, **change))

    def test_exclude_warmup_and_rounding(self):
        def line(n):
            return f'strata decode timing: 3 windows; per layer-window: CPU experts 1.10 ({n} entries)\n'
        self.assertEqual(gate.exposure(line(2)+line(1.11)+line(1.10), 2), 0)
        self.assertEqual(gate.exposure(line(2)+line(1.12)+line(1.10), 2), 1)
        with self.assertRaises(Invalid):
            gate.exposure(line(2), 2)

    def test_fast_but_different_output_or_cache_cannot_advance(self):
        calls = [dict(name=str(i), prompt=str(i), answer='same', n=200, cached=100, out=20,
                      end='stop', ok=True, seconds=1., wall_decode_tps=40, ttft_s=.2, prompt_tps=500)
                 for i in range(8)]
        a = gate.summary(calls, 1)
        c = dict(a, wall_s=1.1)
        b = dict(a, wall_s=.97)
        self.assertTrue(gate.serving([a, b, c])['passed'])
        for change in (dict(wall_s=.98), dict(multi_job_requests=0)):
            self.assertFalse(gate.serving([a, dict(b, **change), c])['passed'])
        for change in (dict(cached=101), dict(answer='also correct'), dict(ok=False)):
            changed = gate.summary([dict(calls[0], **change), *calls[1:]], 1)
            self.assertFalse(gate.serving([a, dict(changed, wall_s=.8), c])['passed'])
