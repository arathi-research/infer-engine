import tempfile
import unittest
from pathlib import Path

from deep256_draft_brake import _bind_probe, _score, study
from deep256_panel import Invalid


class DraftBrake(unittest.TestCase):
    def test_previous_round_only_and_prefix_accounting(self):
        writers = [{'schedule': [(4, 'mtp', 0), (6, 'lookup', 4),
                                 (4, 'mtp', 0), (1, 'single', 0),
                                 (6, 'lookup', 0), (4, 'mtp', 3)]},
                   {'schedule': [(4, 'mtp', 3)]}]
        result = _score(writers)
        lookup = result['sources']['lookup']
        mtp = result['sources']['mtp']
        self.assertEqual((lookup['flagged_rounds'], lookup['rejected_removed'], lookup['accepted_change']), (1, 1, -2))
        self.assertEqual((mtp['flagged_rounds'], mtp['rejected_removed'], mtp['accepted_change']), (1, 0, -1))
        self.assertEqual(lookup['expected_rejected_removed'], {'numerator': 2, 'denominator': 1})
        self.assertEqual(lookup['expected_accepted_change'], {'numerator': -1, 'denominator': 1})
        self.assertEqual(mtp['expected_rejected_removed'], {'numerator': 2, 'denominator': 3})
        self.assertFalse(result['screen'])

    def test_no_flag_leaks_across_writers_or_single_round(self):
        result = _score([{'schedule': [(4, 'mtp', 0)]},
                         {'schedule': [(4, 'mtp', 0), (1, 'lookup', 0), (4, 'mtp', 3)]}])
        self.assertEqual(result['total']['flagged_rounds'], 0)
        self.assertEqual(result['total']['expected_rejected_removed'], {'numerator': 0, 'denominator': 1})
        self.assertFalse(result['screen'])

    def test_flush_must_be_present_and_match_authenticated_panel(self):
        rows = [{'name': name, 'finish': 'stop'} for name in
                ('warm', 'one', 'two', 'three', 'four', 'five', 'six', 'tool',
                 'first-writer-latency')]
        records = [dict(row, at=i) for i, row in enumerate(rows)]
        self.assertEqual(_bind_probe({'probe': rows}, records), rows[:-1])
        with self.assertRaises(Invalid):
            _bind_probe({'probe': rows}, records[:-1])
        wrong = [*records[:-1], dict(records[-1], name='other')]
        with self.assertRaises(Invalid):
            _bind_probe({'probe': rows}, wrong)
        altered_rows = [*rows[:-1], dict(rows[-1], name='other')]
        with self.assertRaises(Invalid):
            _bind_probe({'probe': altered_rows}, wrong)

    def test_altered_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'comparison' / 'A0'
            path.mkdir(parents=True)
            (path / 'schedule.json').write_text('{}')
            with self.assertRaises(Invalid):
                study(Path(root))


if __name__ == '__main__':
    unittest.main()
