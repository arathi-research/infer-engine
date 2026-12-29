import unittest

import deep256_adaptive_study as adaptive
import deep256_arena_schedule as arena
from deep256_panel import Invalid


def _panel():
    blob = arena.BLOB
    arm = dict(dict.fromkeys(adaptive.METRICS, 0), hits=318, lookups=320, cpu_jobs=2,
               cpu_groups=1, cpu_rows=2, dispatches=40, distinct=320, h2d_bytes=9*blob, landings=1)
    maps = dict(dict.fromkeys(arena._MAPS, 0), windows=1, stock_rounds=1, arena_rounds=1)
    rows = [dict(stock=dict(arm, d2h_bytes=blob), arena=arm.copy(), maps=maps.copy()) for _ in range(24)]
    rows[0]['maps']['windows'] += 3
    observed = dict(groups=40, jobs=320, cpu_groups=1, cpu_jobs=2, cpu_rows=2, rows=320)
    native = dict(requests=[observed.copy() for _ in rows],
                  timeline=dict(launches=34, rounds=24, swaps=216, snapshots=24, applied=216))
    payload = dict(version=1, launches=34, decode_windows=24, stock_staged=216, stock_applied=216,
                   stock_pending=0, arena_pending=0, exchange_capacity=32, stock_backed_pairs=850, requests=rows)
    return native, payload


class ArenaSchedule(unittest.TestCase):
    def test_exact_threshold_in_each_stratum_and_no_default_claim(self):
        native, payload = _panel()
        report = arena.decide(native, payload)
        self.assertTrue(report['screen'])
        self.assertFalse(report['native_default']['identified'])
        self.assertFalse(report['deployment'])
        self.assertEqual([(g['writers'], g['stock']['cpu_jobs'], g['arena']['cpu_rows'], g['delta']['d2h_bytes'])
                          for g in report['strata']], [(16, 32, 32, -16*arena.BLOB), (6, 12, 12, -6*arena.BLOB)])
        payload['requests'][1]['stock']['d2h_bytes'] += 3*arena.BLOB
        payload['requests'][17]['stock']['d2h_bytes'] = 0
        report = arena.decide(native, payload)
        self.assertEqual([g['transfer_reduced'] for g in report['strata']], [True, False])
        self.assertFalse(report['screen'])

    def test_trimmed_then_reselected_swaps_can_increase_uploads(self):
        native, payload = _panel()
        row = payload['requests'][16]
        row['maps'].update(stock_trimmed=1, different_admissions=1, changed_windows=1,
                           changed_pair_observations=2, changed_slot_observations=1)
        row['stock']['d2h_bytes'] = 4*arena.BLOB
        row['arena']['h2d_bytes'] += arena.BLOB
        row['arena'].update(hits=317, cpu_rows=3, cpu_jobs=3)
        report = arena.decide(native, payload)
        a, b = report['strata']
        self.assertTrue(a['transfer_reduced'])
        self.assertFalse(a['identical_placement'])
        self.assertFalse(a['no_more_work'])
        self.assertEqual((a['maps']['stock_trimmed'], a['maps']['changed_slot_observations'],
                          a['delta']['h2d_bytes'], a['delta']['cpu_rows'], a['delta']['cpu_jobs']),
                         (1, 1, arena.BLOB, 1, 1))
        self.assertTrue(b['identical_placement'])
        self.assertFalse(report['screen'])

    def test_request_end_difference_fails_even_with_identical_work(self):
        native, payload = _panel()
        payload['requests'][4]['maps'].update(changed_end_pairs=2, changed_end_slots=1)
        report = arena.decide(native, payload)
        self.assertEqual(report['strata'][0]['maps']['changed_request_ends'], 1)
        self.assertEqual(report['strata'][0]['maps']['changed_windows'], 0)
        self.assertTrue(report['strata'][0]['no_more_work'])
        self.assertFalse(report['screen'])

    def test_same_total_stock_work_drift_and_missing_landing_are_rejected(self):
        native, payload = _panel()
        requests = native['requests']
        requests[1]['cpu_jobs'] += 1
        requests[2]['cpu_jobs'] -= 1
        with self.assertRaises(Invalid):
            arena.decide(native, payload)
        native, payload = _panel()
        payload['stock_applied'] -= 1
        with self.assertRaises(Invalid):
            arena.decide(native, payload)

    def test_rejects_work_change_without_visible_slot_change(self):
        native, payload = _panel()
        payload['requests'][2]['arena'].update(hits=317, cpu_rows=3)
        with self.assertRaises(Invalid):
            arena.decide(native, payload)
