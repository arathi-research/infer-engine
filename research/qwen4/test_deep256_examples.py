import json
from pathlib import Path
import tempfile
import unittest

import deep256_examples as examples
import deep256_panel as p


class Examples(unittest.TestCase):
    def setUp(self):
        self.task = p._holdouts()['price']
        self.source = ('def price(count):\n    count = max(0, count)\n'
                       '    return min(295, min(count, 9)*13 + max(0, count-9)*6)')
        self.rows = p._expected(self.task)

    def reply(self):
        return f'```python\n{self.source}\n```\n```json\n{json.dumps(self.rows)}\n```'

    def assist(self):
        return examples.assist(self.reply(), self.task[0], self.task[1], self.task[3][:32])

    def test_public_interpretation_preserves_source_and_corrects_only_values(self):
        self.rows[12][1] = -1
        assisted = self.assist()
        self.assertEqual(assisted.split('```json')[0], self.reply().split('```json')[0])
        self.assertTrue(p.grade_holdout(assisted, self.task)[0])
        self.assertFalse(p.grade_holdout(self.reply(), self.task)[0])

    def test_public_interpretation_does_not_substitute_oracle_or_fix_code(self):
        self.source = 'def price(count):\n    return 17'
        assisted = self.assist()
        self.assertEqual(json.loads(assisted.split('```json')[1][:-3]), [[x, 17] for x, _ in self.rows])
        self.assertFalse(p.grade_holdout(assisted, self.task)[0])

    def test_rejects_bad_programs_even_on_untaken_paths(self):
        for body in ('if count == 52: print(1)\n    return 0', 'return count ** 2',
                     'return True', 'return 1 // count', 'return 79228162514264337593543950336',
                     'return count.bit_length()', 'return count\nimport sys'):
            with self.subTest(body=body), self.assertRaises(p.Invalid):
                self.source = 'def price(count):\n    ' + body
                self.assist()

    def test_public_interpretation_refuses_ambiguous_or_reordered_rows(self):
        self.rows.reverse()
        with self.assertRaises(p.Invalid):
            self.assist()
        self.rows.reverse()
        self.rows[0][1] = True
        with self.assertRaises(p.Invalid):
            self.assist()
        self.rows.pop()
        with self.assertRaises(p.Invalid):
            self.assist()

    def test_corrects_arithmetic_not_raw_score(self):
        self.rows[0][1] = -91
        self.rows[12][1] = 130  # 10 items: 9 at 13 plus 1 at 6
        reply = self.reply()
        table = examples.calculate(reply, self.task)
        self.assertEqual(table['corrected_indices'], [0, 12])
        self.assertFalse(table['raw_solved'])
        self.assertFalse(p.grade_holdout(reply, self.task)[0])
        self.assertTrue(p.grade_holdout(table['verified_answer'], self.task)[0])
        self.assertIn('[[10],123]', table['verified_answer'])
        self.assertIn(self.source, table['verified_answer'])
        self.assertEqual(examples.calculate(table['verified_answer'], self.task)['corrected_indices'], [])

    def test_refuses_wrong_function_even_if_public_examples_pass(self):
        self.source = self.source.replace('    count =', '    if count == 52: return 0\n    count =')
        with self.assertRaises(p.Invalid):
            examples.calculate(self.reply(), self.task)

    def test_refuses_changed_inputs_nonintegers_and_partial_tables(self):
        for bad in ([[0], 0], [[-7.0], 0], [[-7], False], [[-7], 0.0], [[-7]]):
            with self.subTest(row=bad), self.assertRaises(p.Invalid):
                self.rows[0] = bad
                examples.calculate(self.reply(), self.task)
        self.rows.pop(0)
        with self.assertRaises(p.Invalid):
            examples.calculate(self.reply(), self.task)

    def test_missing_receipt_cannot_be_filled_from_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp)
            fingerprints = {'holdout-'+name: {'content': p.digest(name)} for name in p._holdouts()}
            (arm/'result.json').write_text(json.dumps({'fingerprints': fingerprints}))
            (arm/'answers.jsonl').write_text(json.dumps({'content': self.reply()})+'\n')
            with self.assertRaisesRegex(p.Invalid, 'missing or changed'):
                examples.report(arm)
