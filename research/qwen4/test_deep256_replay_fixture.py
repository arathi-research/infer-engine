"""Portable checks on synthetic encodings, without the host's tokenizer or plan."""
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import deep256_panel as panel
import deep256_replay_fixture as replay


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class ReplayFixtureTest(unittest.TestCase):
    def setUp(self):
        self.head = ('system', tuple(range(20017)))
        # Share some of the user turn too. The first different ID is NOT the split.
        common = self.head[1] + (6, 8, 2)
        self.a = ('system/private-a', common + (3,) * 31)
        self.b = ('system/private-b', common + (4,) * 30)
        self.branches = {'branch-a': [sha(self.a[0]), 20051], 'branch-b': [sha(self.b[0]), 20050]}

    def bind(self):
        return replay._bind(self.branches, self.a, self.b, self.head)

    def test_plan_path_must_be_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(SystemExit, 'DEEP256_REPLAY_PLAN'):
                replay.plan_path()
        with patch.dict(os.environ, {'DEEP256_REPLAY_PLAN': '/private/plan.json'}):
            self.assertEqual(replay.plan_path(), Path('/private/plan.json'))

    def test_exact_input_and_private_identity(self):
        result = self.bind()
        self.assertEqual((result.render, result.ids), self.b)
        self.assertEqual(result.split, 20017)
        self.assertEqual(result.render_sha256, sha(self.b[0]))
        self.assertEqual(result.ids_sha256, panel.digest(self.b[1]))
        self.assertEqual(result.prefix_sha256, panel.digest(self.head[1]))
        self.assertEqual(result.suffix_sha256, panel.digest(self.b[1][-33:]))
        self.assertNotIn(self.b[0], repr(result))
        self.assertNotIn(str(self.b[1]), repr(result))
        self.b = self.b[0], self.b[1][:-1] + (9,)
        changed = self.bind()
        self.assertNotEqual(result.fixture_sha256, changed.fixture_sha256)
        self.assertNotEqual(result.suffix_sha256, changed.suffix_sha256)
        self.assertEqual(result.prefix_sha256, changed.prefix_sha256)

    def test_frozen_plan_json_convention_and_drift(self):
        expected = sha('{"a": 1, "b": 2}')
        self.assertEqual(replay._plan('{"b":2,"a":1}', expected), {'a': 1, 'b': 2})
        for bad in ('{"a":1,"b":3}', '{"a":0,"a":1,"b":2}'):
            with self.assertRaises(panel.Invalid):
                replay._plan(bad, expected)

    def test_wrong_cut_even_inside_shared_tokens(self):
        for n in (20016, 20018, 20020):
            with self.subTest(n=n), self.assertRaises(panel.Invalid):
                self.head = 'system', self.b[1][:n]
                self.bind()

    def test_prefix_ids_checked_against_both_branches(self):
        for name in ('a', 'b', 'head'):
            text, ids = original = getattr(self, name)
            with self.subTest(name=name), self.assertRaises(panel.Invalid):
                setattr(self, name, (text, ids[:20016] + (7,) + ids[20017:]))
                self.bind()
            setattr(self, name, original)

    def test_render_or_count_drift_in_either_branch(self):
        for name, row in self.branches.items():
            for i, bad in enumerate((sha('changed'), row[1] - 1)):
                before = row[i]
                with self.subTest(name=name, field=i), self.assertRaises(panel.Invalid):
                    row[i] = bad
                    self.bind()
                row[i] = before

    def test_matching_count_does_not_authorize_truncated_suffix(self):
        self.b = self.b[0], self.b[1][:-1]
        self.branches['branch-b'][1] -= 1
        with self.assertRaises(panel.Invalid):
            self.bind()

    def test_invalid_token_in_either_private_tail(self):
        for name in ('a', 'b'):
            text, ids = original = getattr(self, name)
            for token in (-1, True, 248320):
                with self.subTest(name=name, token=token), self.assertRaises(panel.Invalid):
                    setattr(self, name, (text, ids[:-1] + (token,)))
                    self.bind()
            setattr(self, name, original)

    def test_tail_length_alone_is_not_private_divergence(self):
        self.a = self.a[0], self.b[1] + (9,)
        with self.assertRaises(panel.Invalid):
            self.bind()


if __name__ == '__main__':
    unittest.main()
