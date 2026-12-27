import unittest

import deep256_adaptive_study as study
from deep256_panel import Invalid


class Screen(unittest.TestCase):
    def setUp(self):
        unit = study.down.BLOB_BYTES
        case = dict(dict.fromkeys(study.METRICS, 0), hits=318, lookups=320, cpu_jobs=2, cpu_groups=1,
                    cpu_rows=2, dispatches=40, distinct=320, h2d_bytes=10*unit)
        self.stock = [case.copy() for _ in range(24)]
        self.alt = [dict(case, h2d_bytes=9*unit) for _ in range(24)]
        self.witness = dict(timeline=dict(launches=48, rounds=38, swaps=240),
                            requests=[dict(groups=40, jobs=320, cpu_jobs=2, cpu_rows=2, cpu_groups=1,
                                           rows=320) for _ in range(24)])

    def compare(self):
        strata = []
        for lo, hi in ((1, 17), (17, 23)):
            group = {}
            for name, items in (('stock', self.stock), ('gain_2', self.alt)):
                group[name] = {k: sum(item[k] for item in items[lo:hi]) for k in study.METRICS}
                group['worst_'+name+'_jobs'] = max(item['cpu_jobs'] for item in items[lo:hi])
            strata.append(group)
        return study.decide(self.witness, dict(stock=self.stock, gain_2=self.alt, strata=strata,
                                                windows=48, decode_windows=38))

    def test_exact_threshold_and_second_stratum_not_pooled(self):
        self.assertTrue(self.compare()['screen'])
        self.alt[2]['h2d_bytes'] = 0
        self.alt[22]['d2h_bytes'] = study.down.BLOB_BYTES
        self.assertFalse(self.compare()['screen'])

    def test_cold_and_worst_writer_veto_even_with_equal_total_work(self):
        self.alt[0].update(cpu_rows=3, hits=317)
        self.assertFalse(self.compare()['cold'])
        self.alt[0] = self.stock[0]
        self.alt[3].update(cpu_jobs=3, cpu_rows=3, hits=317)
        self.alt[4].update(cpu_jobs=1, cpu_rows=1, hits=319)
        self.assertFalse(self.compare()['screen'])

    def test_same_total_different_native_request_rejected(self):
        self.stock[3].update(cpu_rows=3, hits=317)
        self.stock[4].update(cpu_rows=1, cpu_jobs=1, hits=319)
        with self.assertRaises(Invalid):
            self.compare()
