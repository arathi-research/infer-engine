import unittest

import deep256_arena_residency as residency
from deep256_panel import Invalid

_GIB = 1 << 30
_PAYLOAD = 40 * 256 * 1_703_936
_HASH = 'a' * 64


def _worker(phase, charge, *, swap=0):
    return dict(phase=phase, cg={'memory.current': charge, 'memory.swap.current': swap})


def _audit(ready, worker_peak, resource_peak, *, candidate=False):
    return dict(native=dict(expert_slots=8500, matched=True,
                            backing_bytes=_PAYLOAD if candidate else 10 * _GIB),
                resources=dict(samples=11, peak_bytes=resource_peak * _GIB,
                               available_bytes=8 * _GIB, gpu_free_mib=1536),
                worker=[_worker('bind', 2 * _GIB), _worker('ready', ready * _GIB),
                        _worker('tick', worker_peak * _GIB), _worker('panel_end', ready * _GIB),
                        _worker('pre_stop', (ready - 1) * _GIB)])


def _bracket():
    audits = dict(A1=_audit(28, 34, 33), B1=_audit(36, 40, 42, candidate=True),
                  B2=_audit(35, 41, 40, candidate=True), A2=_audit(30, 35, 36))
    arms = {label: dict(warm=dict(name='warm'), tool=dict(name='tool'),
                        cases=[dict(verified=True) for _ in range(22)]) for label in audits}
    return arms, audits


class ArenaResidencyTest(unittest.TestCase):
    def test_ready_and_union_peak_compare_each_arena_to_each_control(self):
        arms, audits = _bracket()
        report = residency._score(arms, audits, _HASH)
        self.assertTrue(report['screen'])
        self.assertEqual(report['analytic_full_payload_bytes'], _PAYLOAD)
        self.assertEqual(report['evidence_sha256'], _HASH)
        for candidate, control, ready, peak in (('B1', 'A1', 8, 8), ('B1', 'A2', 6, 6),
                                                 ('B2', 'A1', 7, 7), ('B2', 'A2', 5, 5)):
            row = report['comparisons'][candidate][control]
            self.assertEqual((row['ready_delta_bytes'], row['peak_delta_bytes']), (ready * _GIB, peak * _GIB))
        self.assertEqual(report['arms']['B1']['resource_peak_bytes'], 42 * _GIB)
        self.assertEqual(report['arms']['B2']['worker_peak_bytes'], 41 * _GIB)
        self.assertEqual(report['arms']['B1']['reported_backing_bytes'], _PAYLOAD)
        self.assertEqual(report['arms']['A1']['reported_backing_bytes'], 10 * _GIB)

    def test_phase_charges_and_ticks_do_not_hide_a_shutdown_spike(self):
        arms, audits = _bracket()
        rows = audits['B2']['worker']
        rows.insert(0, _worker('tick', 3 * _GIB))
        rows.insert(2, _worker('tick', 4 * _GIB))
        rows[-1] = _worker('pre_stop', 42 * _GIB + 1)
        report = residency._score(arms, audits, _HASH)
        worker = report['arms']['B2']
        self.assertEqual(worker['boundary_bytes'], dict(bind=2 * _GIB, ready=35 * _GIB,
                                                       panel_end=35 * _GIB, pre_stop=42 * _GIB + 1))
        coverage = worker['tick_coverage']
        self.assertEqual(coverage['before_bind'], dict(samples=1, peak_bytes=3 * _GIB))
        self.assertEqual(coverage['loading'], dict(samples=1, peak_bytes=4 * _GIB))
        self.assertEqual(coverage['panel_including_grading'], dict(samples=1, peak_bytes=41 * _GIB))
        self.assertEqual(coverage['after_panel'], dict(samples=0, peak_bytes=None))
        self.assertEqual(report['comparisons']['B2']['A1']['peak_delta_bytes'], 8 * _GIB + 1)
        self.assertFalse(report['comparisons']['B2']['A1']['charge_ok'])
        self.assertTrue(report['comparisons']['B2']['A2']['screen'])
        self.assertFalse(report['screen'])

    def test_ready_breach_is_not_masked_by_passing_peaks(self):
        arms, audits = _bracket()
        audits['B1']['worker'][1] = _worker('ready', 36 * _GIB + 1)
        report = residency._score(arms, audits, _HASH)
        pair = report['comparisons']['B1']['A1']
        self.assertEqual(pair['ready_delta_bytes'], 8 * _GIB + 1)
        self.assertEqual(pair['peak_delta_bytes'], 8 * _GIB)
        self.assertFalse(pair['screen'])
        self.assertTrue(report['comparisons']['B1']['A2']['screen'])
        self.assertFalse(report['screen'])

    def test_capacity_floors_and_swap_are_independent_of_charge_delta(self):
        for field, value in (('available_bytes', 8 * _GIB - 1), ('gpu_free_mib', 1535),
                             ('peak_bytes', 53 * _GIB + 1), ('swap', 4096)):
            arms, audits = _bracket()
            row = audits['A2']
            if field == 'swap':
                row['worker'][0] = _worker('bind', 2 * _GIB, swap=value)
            else:
                row['resources'][field] = value
            with self.subTest(field=field):
                report = residency._score(arms, audits, _HASH)
                self.assertFalse(report['arms']['A2']['headroom_ok'])
                self.assertTrue(report['comparisons']['B1']['A2']['charge_ok'])
                self.assertFalse(report['screen'])

    def test_more_free_device_memory_can_be_paid_for_with_fewer_expert_slots(self):
        arms, audits = _bracket()
        audits['B2']['native']['expert_slots'] -= 2
        audits['B2']['resources']['gpu_free_mib'] += 1
        report = residency._score(arms, audits, _HASH)
        pair = report['comparisons']['B2']['A1']
        self.assertEqual((pair['gpu_free_delta_mib'], pair['slot_delta'], pair['gpu_expert_payload_delta_bytes']),
                         (1, -2, -3_407_872))
        self.assertTrue(pair['charge_ok'])
        self.assertFalse(report['screen'])

    def test_rounding_does_not_hide_a_different_payload_or_unmatched_native_path(self):
        printed = round(round(_PAYLOAD / _GIB, 2) * _GIB)
        for fields, expected in ((dict(backing_bytes=printed, backing_bytes_rounded=True), True),
                                 (dict(backing_bytes=printed - _GIB, backing_bytes_rounded=True), False),
                                 (dict(matched=False), False), (dict(expert_slots=8501), False)):
            arms, audits = _bracket()
            audits['B2']['native'].update(fields)
            with self.subTest(fields=fields):
                self.assertIs(residency._score(arms, audits, _HASH)['screen'], expected)

    def test_partial_or_misordered_bookends_and_missing_monitor_are_ineligible(self):
        for boundary in ('missing', 'duplicate', 'reordered', 'after_stop', 'no_monitor', 'short_panel'):
            arms, audits = _bracket()
            rows = audits['B2']['worker']
            if boundary == 'missing':
                rows.pop(3)
            elif boundary == 'duplicate':
                rows.insert(2, rows[1])
            elif boundary == 'reordered':
                rows[1], rows[3] = rows[3], rows[1]
            elif boundary == 'after_stop':
                rows.append(_worker('tick', 32 * _GIB))
            elif boundary == 'no_monitor':
                audits['B2']['resources']['samples'] = 0
            else:
                arms['B2']['cases'].pop()
            with self.subTest(boundary=boundary), self.assertRaises(Invalid):
                residency._score(arms, audits, _HASH)

    def test_accounting_ignores_clock_fields_but_rejects_bad_binding(self):
        arms, audits = _bracket()
        expected = residency._score(arms, audits, _HASH)
        arms['B1']['wall_s'] = -2.0
        audits['A2']['startup_s'] = 17.0
        audits['B1']['worker'][1]['observed'] = -1.0
        self.assertEqual(residency._score(arms, audits, _HASH), expected)
        with self.assertRaises(Invalid):
            residency._score(arms, audits, 'a' * 63)
        del audits['B2']
        with self.assertRaises(Invalid):
            residency._score(arms, audits, _HASH)


if __name__ == '__main__':
    unittest.main()
