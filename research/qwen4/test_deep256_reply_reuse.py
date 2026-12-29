from copy import deepcopy
import unittest

from deep256_panel import Invalid, digest
import deep256_reply_reuse as reuse
from test_deep256_cta_panel import PortablePanel


class ReplyReuse(unittest.TestCase):
    def setUp(self):
        self.fixture = PortablePanel()
        self.first = self.fixture.measure()
        self.second = deepcopy(self.first)

    def compare(self):
        return reuse._compare(self.fixture.manifest, self.fixture.long_manifest, self.first, self.second)

    def test_only_repeat_work_saved_even_with_different_cache_coverage(self):
        row = self.second['long'][0]
        row['cached'] -= 100
        row['native'].update(cache_n=row['cached'], prompt_n=row['n']-row['cached'],
                             prompt_per_second=4.*(row['n']-row['cached']))
        result = self.compare()
        self.assertTrue(result['screen'])
        warm = result['groups']['warm_transfer']
        self.assertEqual(warm['cache_count_changes'], 1)
        forward, reverse = warm['A1_to_A2'], warm['A2_to_A1']
        self.assertEqual(forward['avoided_input_positions'], sum(r['n'] for r in self.second['long']))
        self.assertEqual(forward['avoided_read_positions']-reverse['avoided_read_positions'], 100)
        self.assertEqual(forward['avoided_decode_tokens'], 6*20)
        short = result['groups']['short_transfer']['A1_to_A2']
        self.assertEqual(short['avoided_read_positions'], short['avoided_input_positions'])

    def test_equal_verified_totals_do_not_cancel_identity_losses(self):
        checked = [i for i, row in enumerate(self.first['cases']) if row['holdout'] is True]
        self.first['cases'][checked[0]].update(holdout=False, verified=False, code='holdout')
        self.second['cases'][checked[1]].update(primary=False, verified=False, code='mismatch')
        result = self.compare()
        self.assertFalse(result['screen'])
        group = result['groups']['short_original']
        self.assertEqual((group['independent_pairs'], group['independent_changes']), (4, 1))
        self.assertEqual((group['primary_changes'], group['verified_changes']), (1, 2))
        for direction in ('A1_to_A2', 'A2_to_A1'):
            self.assertEqual((group[direction]['lost'], group[direction]['gained']), (1, 1))

    def test_changed_answer_blocks_even_when_both_pass(self):
        self.first['cases'][-1]['answer'] = digest('different')
        result = self.compare()
        self.assertFalse(result['screen'])
        self.assertEqual(result['groups']['short_transfer']['answer_changes'], 1)
        self.assertEqual(result['groups']['warm_transfer']['answer_changes'], 0)

    def test_reject_swapped_requests_and_context_or_grade_drift(self):
        for field in ('name', 'request', 'prompt'):
            self.second = deepcopy(self.first)
            a, b = self.second['long'][:2]
            a[field], b[field] = b[field], a[field]
            with self.subTest(field=field), self.assertRaises(Invalid):
                self.compare()
        for key, value in (('seed', digest('wrong')), ('cache', 0), ('verified', False)):
            self.second = deepcopy(self.first)
            row = self.second['long'][0]
            if key == 'seed':
                self.second['seed']['answer'] = value
            elif key == 'cache':
                row['native']['cache_n'] = value
            else:
                row[key] = value
            with self.subTest(key=key), self.assertRaises(Invalid):
                self.compare()

    def test_shared_short_body_substitution_is_not_a_match(self):
        request = digest('unrelated')
        self.fixture.manifest[1]['request'] = request
        for panel in (self.first, self.second):
            panel['cases'][0]['request'] = request
        with self.assertRaisesRegex(Invalid, 'short request drift'):
            self.compare()


if __name__ == '__main__':
    unittest.main()
