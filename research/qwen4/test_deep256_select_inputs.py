import unittest

from deep256_panel import Invalid
import deep256_select_inputs as inputs
from test_deep256_revision_evidence import fixture


class DispatchedSuffix(unittest.TestCase):
    def test_equal_totals_cannot_shift_the_only_exposure_to_a_control(self):
        prompt = next(x for x in fixture()[0] if x.startswith('strata serve: prompt '))
        suffix = 'strata serve: suffix drafts: 1 windows, 0 of 2 drafts accepted'
        expected = dict(suffix_offered=2, writer_suffix_offered=2)
        for position in (0, 1, 22, 23):
            lines = [prompt] * 24
            lines.insert(position + 1, suffix)
            if position in (0, 23):
                with self.assertRaises(Invalid):
                    inputs._exposure('\n'.join(lines), expected)
            else:
                observed = inputs._exposure('\n'.join(lines), expected)
                self.assertEqual(observed, [2 if i == position else 0 for i in range(24)])

    def test_partial_panel_is_not_complete_when_the_missing_writer_had_no_suffix(self):
        prompt = next(x for x in fixture()[0] if x.startswith('strata serve: prompt '))
        with self.assertRaises(Invalid):
            inputs._exposure('\n'.join([prompt]*23), dict(suffix_offered=0, writer_suffix_offered=0))
