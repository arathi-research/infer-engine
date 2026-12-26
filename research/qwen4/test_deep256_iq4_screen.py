import unittest

from deep256_iq4_screen import summarize


class KernelScreen(unittest.TestCase):
    def setUp(self):
        self.rows = [f'{isa} {nt} 100 {95 if nt == 1 else 103} 110'
                     for isa in (0, 1) for nt in (1, 4) for _ in range(17)]

    def test_require_both_brackets_and_both_isas(self):
        self.assertTrue(summarize(self.rows)['advance'])
        # Faster than the average control, but not the faster flanking control.
        self.rows[-9:] = ['1 4 110 104 100'] * 9
        self.assertFalse(summarize(self.rows)['advance'])
        self.rows[-9:] = ['1 4 110 103 100'] * 9
        self.rows[:9] = ['0 1 100 96 110'] * 9
        self.assertFalse(summarize(self.rows)['advance'])

    def test_reject_incomplete_or_nonfinite_brackets(self):
        for rows in (self.rows[:-1], [*self.rows[:-1], '1 4 100 nan 100']):
            with self.assertRaises(SystemExit):
                summarize(rows)
