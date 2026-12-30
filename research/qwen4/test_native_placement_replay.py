"""Deterministic CPU-only fixed-route replay controls."""
import copy
from hashlib import sha256
import unittest

import deep256_campaign_down as down
import deep256_static_residency as placement
import native_placement_replay as replay
import run_native_smoke as smoke


def fixture():
    order = list(range(placement.PAIRS))
    original = [list(range(256)) if layer < 16 else [] for layer in range(40)]

    def window(position, width):
        routes = ''.join(f'{expert | (256 if layer < 16 else 0):04x}'
                         for layer in range(40) for _ in range(width) for expert in range(8))
        return {'position': position, 'width': width, 'commit': width, 'routes': routes}

    return [[window(0, 2), window(2, 1)], [window(0, 1)]], order, original


def bound_profile(order):
    raw = placement.encode_profile(order)
    profile = '/pack/expert-profile-40x256.bin'
    plan = {
        'argv': ['--pack', '/pack', '--native', '/model/trunk40.gguf',
                 '--expert-slots', '4096', '--workers', '13'],
        'inputs': {
            profile: {'sha': sha256(raw).hexdigest()},
            '/pack/native_experts.txt': {'sha': down.PINS['native_layout']},
            '/model/trunk40.gguf': {'sha': smoke.TRUNK_SHA},
        },
    }
    return plan, profile, raw


class PlacementReplay(unittest.TestCase):
    def test_grouped_jobs_and_weighted_rows_are_distinct(self):
        histories, order, original = fixture()
        result = replay.replay(histories, order, original, 4096)
        self.assertEqual((result['requests'], result['windows'], result['committed_rows'],
                          result['route_entries']), (2, 3, 4, 1280))
        cpu = result['policies']['original']
        self.assertEqual(cpu['cpu_jobs'], {'total': 24*8*3, 'min_request': 24*8, 'max_request': 24*8*2})
        self.assertEqual(cpu['cpu_rows'], {'total': 24*8*4, 'min_request': 24*8, 'max_request': 24*8*3})
        self.assertEqual(cpu['resident_jobs'], {'total': 384, 'min_request': 128, 'max_request': 256})
        self.assertEqual(cpu['resident_rows'], {'total': 512, 'min_request': 128, 'max_request': 384})
        self.assertEqual(result['slot_bytes'], 1_703_936)
        self.assertEqual(result['slab_bytes'],
                         {'original': 6_979_321_856, 'candidate_9350': 15_931_801_600,
                          'candidate_selected': 6_979_321_856})
        self.assertEqual(cpu['cpu_blob_work_bytes'],
                         {'total': 576 * 1_703_936, 'min_request': 192 * 1_703_936,
                          'max_request': 384 * 1_703_936})
        self.assertEqual(cpu['resident_blob_work_bytes']['total'], 384 * 1_703_936)
        self.assertEqual(cpu['worst_layer_window_jobs'], 8)
        self.assertEqual(cpu['worst_layer_window_rows'], 16)
        self.assertEqual(cpu['cpu_active_layer_windows']['total'], 24*3)
        self.assertEqual(result['policies']['candidate_selected'], cpu)
        self.assertEqual(result['policies']['candidate_9350']['cpu_rows']['total'], 3*8*4)
        self.assertEqual(result['policies']['candidate_9350']['cpu_blob_work_bytes']['total'], 72 * 1_703_936)
        self.assertEqual(result['policies']['candidate_9350']['resident_rows']['total'], 1_184)

    def test_partial_overlap_uses_one_blob_per_expert_job_not_one_per_row(self):
        histories, order, original = fixture()
        first = histories[0][0]
        # At layer 16 the second row shares only experts 4..7 with the first.
        offset = (16*2 + 1)*8*4
        first['routes'] = (first['routes'][:offset] + ''.join(f'{expert:04x}' for expert in range(4, 12)) +
                           first['routes'][offset + 8*4:])
        result = replay.replay(histories, order, original, 4100)
        self.assertEqual(result['slab_bytes']['candidate_selected'], 6_986_137_600)
        self.assertEqual(result['policies']['original']['worst_layer_window_jobs'], 12)
        selected = result['policies']['candidate_selected']
        self.assertEqual(selected['cpu_rows']['total'], 756)
        self.assertEqual(selected['resident_rows']['total'], 524)
        self.assertEqual(selected['cpu_blob_work_bytes']['total'], 568 * 1_703_936)
        self.assertEqual(selected['resident_blob_work_bytes']['total'], 396 * 1_703_936)

    def test_flags_duplicate_experts_and_truncation_rejected(self):
        histories, order, original = fixture()
        for transform in (lambda s: '0000'+s[4:], lambda s: s[:4]+s[:4]+s[8:], lambda s: s[:-4]):
            bad = copy.deepcopy(histories)
            bad[0][0]['routes'] = transform(bad[0][0]['routes'])
            with self.subTest(transform=transform), self.assertRaises(ValueError):
                replay.replay(bad, order, original, 5000)

    def test_reordered_or_partial_windows_rejected(self):
        histories, order, original = fixture()
        reordered = [list(reversed(histories[0])), histories[1]]
        with self.assertRaises(ValueError):
            replay.replay(reordered, order, original, 5000)
        for fields in ({'position': 1}, {'position': False}, {'commit': 1},
                       {'commit': 2.0}, {'width': 9}, {'width': True}, {'routes': None}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replay.replay([[dict(histories[0][0], **fields)]], order, original, 5000)
        for partial in ([], [None], [{'width': 1, 'position': 0, 'commit': 1}]):
            with self.subTest(partial=partial), self.assertRaises(ValueError):
                replay.replay([partial], order, original, 5000)

    def test_unsupported_map_rank_and_budget_rejected(self):
        histories, order, original = fixture()
        bad = copy.deepcopy(original)
        bad[0][0], bad[0][1] = bad[0][1], bad[0][0]
        with self.assertRaises(ValueError):
            replay.replay(histories, order, bad, 5000)
        for budget in (0, 9351, True, 1.0):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                replay.replay(histories, order, original, budget)
        bad_order = order.copy()
        bad_order[1] = bad_order[0]
        with self.assertRaises(ValueError):
            replay.replay(histories, bad_order, original, 5000)

    def test_capture_profile_rejects_reranking_even_if_original_slots_stay_equal(self):
        _, order, _ = fixture()
        plan, _, raw = bound_profile(order)
        self.assertEqual(replay._capture_profile(plan, raw), order)
        # Reordering the tail leaves the observed 4096-slot map unchanged but
        # can move an expert across either candidate's prefix boundary.
        order[9349], order[9350] = order[9350], order[9349]
        with self.assertRaisesRegex(ValueError, 'profile digest'):
            replay._capture_profile(plan, placement.encode_profile(order))

    def test_capture_profile_rejects_malformed_rank_and_inverse(self):
        _, order, _ = fixture()
        for kind in ('short', 'header', 'pair', 'inverse'):
            plan, profile, raw = bound_profile(order)
            if kind == 'short':
                raw = raw[:-1]
            elif kind == 'header':
                raw = b'FAIL' + raw[4:]
            elif kind == 'pair':
                raw = raw[:28] + raw[24:28] + raw[32:]
            else:
                raw = raw[:-4] + bytes(4)
            plan['inputs'][profile]['sha'] = sha256(raw).hexdigest()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                replay._capture_profile(plan, raw)

    def test_capture_profile_requires_model_layout_and_rank_from_its_pack(self):
        _, order, _ = fixture()
        plan, profile, raw = bound_profile(order)
        for asset in ('/model/trunk40.gguf', '/pack/native_experts.txt', profile):
            changed = copy.deepcopy(plan)
            changed['inputs']['/other' + asset] = changed['inputs'].pop(asset)
            with self.subTest(asset=asset), self.assertRaises(ValueError):
                replay._capture_profile(changed, raw)


if __name__ == '__main__':
    unittest.main()
