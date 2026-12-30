"""Matched observations must not conflate a cache hit with a changed expert."""
from copy import deepcopy
import unittest

import native_release_oracle as oracle


def window(pos, width, hit=False):
    ordered = ''.join(f'{expert + (256 if hit else 0):04x}' for expert in range(8))
    return dict(pos=pos, width=width, layers=[['0'*16, ordered*width] for _ in range(40)])


def pair():
    probe = dict(first=window(0, 8), suffix=window(512, 8), final=window(728, 1), committed=729,
                 top=[[4, 9.125], [8, 9.0]])
    cold = dict(ids=[5]*29+[4], text='first', prompt_tokens=700, completion_tokens=30,
                finish_reason='length', stop_id=None, session=dict(op='save', committed=729,
                pending=4, reused=0, captured_bytes=100, restored_bytes=0, cache_bytes=200, first={}), probe=probe)
    warm = deepcopy(cold)
    warm['session'].update(op='reuse', reused=512, captured_bytes=0, restored_bytes=200)
    warm['probe']['first'] = deepcopy(probe['suffix'])
    return [cold, warm]


class DecisionBoundary(unittest.TestCase):
    def test_interleaved_projects_retain_distinct_entries_and_replace_siblings(self):
        row = dict(owner='user', workspace='space', revision='original', share='one',
                   generation=1, branch='private', cut=8)
        ids = list(range(10))
        a = oracle._entry_key(row, ids)
        sibling = oracle._entry_key(dict(row, branch='other'), ids[:8] + [501])
        b = oracle._entry_key(dict(row, share='two'), ids)
        self.assertNotEqual(a, oracle._entry_key(row, [1] + ids[1:]))
        self.assertNotEqual(a, oracle._entry_key(dict(row, revision='edited'), ids))
        totals = {}
        image = 66_168_872 + 9_440 * 8
        cost = image + 20_000
        save = oracle.gdn._capture_charge
        save(totals, a, cost, image, 8, 0)
        with self.assertRaisesRegex(ValueError, 'retained charge'):
            save(totals, b, cost, image, 8, 0)
        save(totals, b, 2 * cost, image, 8, 0)
        save(totals, sibling, 2 * cost, image, 8, 0)
        for total in (cost, 2 * cost + 1, 3 * cost):
            with self.assertRaisesRegex(ValueError, 'retained charge'):
                save(totals, sibling, total, image, 8, 0)

    def test_residency_changes_do_not_count_as_route_changes(self):
        a, b = window(0, 8), window(0, 8, True)
        b['layers'][1][0] = 'a'*16
        moved = oracle._contrast(a, b)
        self.assertEqual((moved['first_moved_layer'], moved['first_activation_layer']), (0, 1))
        self.assertIsNone(moved['first_route_layer'])
        b['layers'][4][1] = '0108' + b['layers'][4][1][4:]
        self.assertEqual(oracle._contrast(a, b)['first_route_layer'], 4)

    def test_actual_rank_mask_and_absolute_position_must_match(self):
        residency = [[] for _ in range(40)]
        cold, warm = pair()
        oracle._probe(cold, 512, residency)
        oracle._probe(warm, 512, residency)
        for name, patch in [('first', window(0, 8)), ('suffix', window(512, 8, True)),
                            ('final', window(729, 1)), ('final', window(728, 8)), ('committed', 728)]:
            with self.subTest(field=name), self.assertRaises(ValueError):
                oracle._probe(dict(warm, probe=dict(warm['probe'], **{name: patch})), 512, residency)
        warm['probe']['first']['layers'][2][0] = '1'*16
        with self.assertRaisesRegex(ValueError, 'restored first'):
            oracle._probe(warm, 512, residency)

    def test_cannot_infer_a_margin_from_the_prompt_or_a_different_winner(self):
        for top in (None, [[8, 12], [4, 9]], [[4, 10], [4, 8]], [[4, 0], [8, 1]],
                    [[4, True], [8, 0]], [[4, 1], [True, 0]], [[4, 1], [8, float('nan')]],
                    [[4, 2**2048], [8, 0]], [[4, 1], [248320, 0]]):
            with self.subTest(top=top), self.assertRaises(ValueError):
                oracle._top(top, 4)

    def test_warm_and_process_drift_block_an_otherwise_matching_pick(self):
        rows = [r for _ in range(3) for r in pair()]
        self.assertIsNone(oracle._stability({'A1': rows}))
        rows[3]['probe']['suffix']['layers'][0][0] = '2'*16
        self.assertEqual(oracle._stability({'A1': rows})['field'], 'restore.suffix')
        rows[3]['probe']['suffix']['layers'][0][0] = '0'*16
        repeated = deepcopy(rows)
        repeated[4]['probe']['first']['layers'][5][0] = '3'*16
        self.assertEqual(oracle._stability({'A1': rows, 'A2': repeated})['field'], 'repeat.probe')

    def test_same_history_before_a_swap_not_same_winner_or_changed_history(self):
        a, b = pair()[0], pair()[0]
        with self.assertRaises(ValueError):
            oracle._case(0, a, b)
        b['probe']['top'] = [[8, 9.25], [4, 9.0]]
        b['ids'][-1] = 8
        summary = oracle._case(0, a, b)
        self.assertEqual((summary['position'], summary['margin_a'], summary['margin_b'], summary['swapped']),
                         (29, 0.125, 0.25, True))
        b['ids'][0] = 1
        with self.assertRaises(ValueError):
            oracle._case(0, a, b)


if __name__ == '__main__':
    unittest.main()
