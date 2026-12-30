"""Portable fixture contract tests; no model, worker, or network."""
import json
import unittest

import native_long_inputs as inputs


class Reference:
    def raw(self, text):
        ids = []
        i = 0
        while i < len(text):
            if text.startswith(inputs._UNIT, i):
                ids.append(1000)
                i += len(inputs._UNIT)
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, ids):
        return ''.join(inputs._UNIT if i == 1000 else chr(i) for i in ids)

    def render(self, request):
        text = '<chat>' + request['prompt'] + '</chat>'
        return text, self.raw(text)


class LongInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = Reference()
        cls.plan = inputs.make_plan({}, cls.ref)

    def test_exact_independent_lengths_and_bounded_requests(self):
        rows = self.plan['requests']['A']
        specs = self.plan['specs']['A1']['requests']
        self.assertEqual(len(rows), inputs.NROWS)
        self.assertEqual([len(specs[i]['prompt_ids']) for i in inputs.LONG_ROWS], list(inputs.TARGETS))
        self.assertLess(sum(len(s['prompt_ids']) for s in specs), inputs.MAX_PREFILL)
        self.assertLessEqual(len(json.dumps(rows).encode()), inputs.MAX_INPUT_BYTES)
        for index, ordinal in enumerate(inputs.LONG_ROWS):
            prompt = rows[ordinal]['prompt']
            self.assertEqual(rows[ordinal]['op'], 'reset')
            self.assertEqual(rows[ordinal + 1]['op'], 'append')
            for word in inputs._ANSWERS[index]:
                self.assertIn(word, prompt)
            for decoy in ('lemon', 'copper', 'jade'):
                self.assertIn(decoy, prompt)
            for branch, secret in enumerate(inputs._RECEIPTS):
                self.assertEqual(prompt.count(secret), int(index == branch))
                self.assertNotIn(secret, rows[ordinal + 1]['prompt'])
            self.assertLess(prompt.index('Actual head'), len(prompt) // 10)
            self.assertGreater(prompt.index('Actual end'), 8 * len(prompt) // 10)
            self.assertEqual(rows[ordinal]['branch'], rows[ordinal + 1]['branch'])
        self.assertEqual([rows[i]['op'] for i in (2, 5, 8, 13)], ['reset'] * 4)

    def test_sibling_private_suffix_and_revision(self):
        rows = self.plan['requests']['A']
        specs = self.plan['specs']['A1']['requests']
        cut = rows[9]['cut']
        self.assertGreaterEqual(cut, 8)
        self.assertEqual([rows[i]['op'] for i in (9, 10, 11, 12)], ['save', 'reuse', 'reuse', 'reuse'])
        self.assertNotEqual(rows[9]['branch'], rows[10]['branch'])
        self.assertNotEqual(rows[9]['revision'], rows[11]['revision'])
        self.assertEqual(rows[9]['revision'], rows[12]['revision'])
        for i in (10, 11, 12):
            self.assertEqual(specs[9]['prompt_ids'][:cut], specs[i]['prompt_ids'][:cut])
        self.assertNotEqual(specs[9]['prompt_ids'][cut:], specs[10]['prompt_ids'][cut:])

    def test_preflight_requires_official_reference(self):
        with self.assertRaisesRegex(ValueError, 'official'):
            inputs.preflight(self.plan, self.ref, None, 'a' * 64, None)


if __name__ == '__main__':
    unittest.main()
