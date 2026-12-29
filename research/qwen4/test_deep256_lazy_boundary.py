"""Synthetic cold writer batches; no installed tokenizer or service."""
import unittest

from deep256_lazy_boundary import analyze
from deep256_panel import Invalid


TURN = 248045


def siblings(prefix, suffix, public):
    return [(prefix + [task] + suffix, public, public - 1) for task in (1, 2)]


class LazyBoundary(unittest.TestCase):
    def test_only_first_noninitial_marker_can_be_root(self):
        for at, expected in ((2047, 0), (2048, 2048)):
            prefix = [TURN] + [4] * (at - 1) + [TURN, 5, TURN]
            rows = siblings(prefix, [TURN, 6], len(prefix))
            self.assertEqual(analyze(rows), dict(public_tokens=len(prefix), natural_tokens=expected,
                                                 legacy_pin_tokens=len(prefix) - 1))

    def test_last_turn_must_be_public_and_a_cut_for_every_writer(self):
        rows = siblings([TURN, 4, 5, TURN], [6], 3)
        self.assertEqual(analyze(rows)['natural_tokens'], 3)
        # Matching text beyond the declared scope cannot enlarge it.
        self.assertEqual(analyze([(ids, 2, 1) for ids, _, _ in rows])['natural_tokens'], 0)
        rows.append(((TURN, 4, 5, TURN, 3, TURN, 6), 3, 2))
        self.assertEqual(analyze(rows)['natural_tokens'], 0)

    def test_longest_common_cut_not_latest_per_writer(self):
        prefix = [TURN] + [4] * 2047 + [TURN, 5, TURN]
        rows = siblings(prefix, [6], 2050)
        self.assertEqual(analyze(rows)['natural_tokens'], 2050)
        rows[1][0].extend([TURN, 6])
        self.assertEqual(analyze(rows)['natural_tokens'], 2048)

    def test_periodic_limit_and_no_artificial_chunk_cut(self):
        rows = siblings([TURN] + [4] * 16379, [TURN, 6], 16000)
        self.assertEqual(analyze(rows)['natural_tokens'], 0)
        rows[1][0].append(6)
        with self.assertRaises(Invalid):
            analyze(rows)

    def test_rejects_malformed_and_nontext_ids_even_in_private_suffix(self):
        for token in (-1, 248320, True, 1.0, 248056, 248057):
            rows = siblings([TURN, 4, 5], [6], 3)
            rows[1][0][-1] = token
            with self.assertRaises(Invalid):
                analyze(rows)

    def test_requires_distinct_writers_and_consistent_resolved_scopes(self):
        a, b = siblings([TURN, 4, 5, 6], [TURN, 7], 4)
        ids = b[0]
        for rows in ([], [a], [a, ()], [a, ([], 4, 3)], [a, (tuple(a[0]), 4, 3)],
                     [a, (ids, 5, 3)], [a, (ids, 4, 2)], [a, ([TURN, 4, 5, 9, 2, TURN, 7], 4, 3)]):
            with self.assertRaises(Invalid):
                analyze(rows)
        for public, legacy in ((4, 0), (4, True), (4.0, 3), (4, 4), (4, 5), (6, 3), (7, 3)):
            with self.assertRaises(Invalid):
                analyze([(a[0], public, legacy), (ids, public, legacy)])
