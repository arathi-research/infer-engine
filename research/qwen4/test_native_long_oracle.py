"""Portable long capture tests using synthetic, privately decoded output."""
import json
import unittest

import native_long_inputs as fixture
import native_long_oracle as oracle


class Tokens:
    def __init__(self):
        answers = [' '.join(x) for x in fixture._ANSWERS] + list(fixture._RECEIPTS) + list(fixture._SHORT.values()) + ['wrong']
        self.values = {index + 10: value for index, value in enumerate(dict.fromkeys(answers))}
        self.ids = {value: key for key, value in self.values.items()}

    def decode(self, ids):
        return ''.join(self.values.get(i, '?') for i in ids)


def bundle(rows):
    return {'output': b''.join((json.dumps(row) + '\n').encode() for row in rows)}


def capture(tokens):
    ops = ('reset', 'append', 'reset', 'reset', 'append', 'reset', 'reset', 'append',
           'reset', 'save', 'reuse', 'reuse', 'reuse', 'reset')
    prompts = (32768, 3, 10, 131072, 3, 10, 250000, 3, 10, 20, 20, 20, 20, 10)
    requests = [dict(op=op, cut=8 if i in (9, 10, 11, 12) else 0) for i, op in enumerate(ops)]
    specs = [dict(prompt_ids=[1] * size, max_tokens=8) for size in prompts]
    diagnostic = dict(requests={'A': requests}, specs={'A1': dict(requests=specs)})
    rows = []
    position = 0
    image, retained = 66_168_872 + 9440 * 8, 66_168_872 + 9440 * 8 + 100
    for i, (op, size) in enumerate(zip(ops, prompts)):
        if i in fixture.LONG_ROWS:
            text = ' '.join(fixture._ANSWERS[fixture.LONG_ROWS.index(i)])
        elif i in fixture.APPEND_ROWS:
            text = fixture._RECEIPTS[fixture.APPEND_ROWS.index(i)]
        else:
            text = fixture._SHORT[i]
        if op != 'append':
            position = 0
        position += size + 1
        save, hit, miss = i == 9, i in (10, 12), i == 11
        meta = dict(op=op, committed=position, pending=None, reused=8 if hit else 0,
                    captured_bytes=image if save else 0, restored_bytes=2 * image if hit else 0,
                    cache_bytes=retained if 9 <= i <= 12 else 0, first_ns=100, elapsed_ns=200,
                    gdn_mode='host', capture_ns=1 if save else 0, restore_ns=1 if hit or miss else 0,
                    gdn_device_bytes=0, gdn_d2d_bytes=0, gdn_status_bytes=0)
        rows.append(dict(text=text, ids=[tokens.ids[text]], prompt_tokens=size, completion_tokens=1,
                         finish_reason='stop', stop_id=248046, session=meta))
    return diagnostic, rows


class LongOracle(unittest.TestCase):
    def setUp(self):
        tokens = Tokens()
        self.tokens = tokens
        self.ref = tokens
        self.plan, self.rows = capture(tokens)

    def check(self):
        return oracle._measure(self.plan, oracle._rows(bundle(self.rows)), self.ref)

    def test_exact_capture_and_sanitized_metrics(self):
        result = self.check()
        self.assertIsNone(result['difference'])
        metrics = result['metrics']['arms']['A1']
        self.assertLess(metrics['prefill_tokens'], fixture.MAX_PREFILL)
        self.assertEqual(metrics['rows'][7]['committed'], 250005)
        serialized = json.dumps(result)
        for word in ('maple', 'turquoise', *fixture._RECEIPTS):
            self.assertNotIn(word, serialized)

    def test_wrong_valid_answer_is_difference_not_malformed(self):
        self.rows[10]['ids'] = [self.tokens.ids['wrong']]
        self.rows[10]['text'] = 'wrong'
        result = self.check()
        self.assertEqual(result['difference'], dict(arm='A1', request=10, field='answer'))
        self.assertNotIn('wrong', json.dumps(result))

    def test_previous_private_receipt_does_not_count_as_recall(self):
        for i in (4, 7):
            self.rows[i].update(text=self.rows[1]['text'], ids=self.rows[1]['ids'])
        result = self.check()
        self.assertEqual(result['difference'], dict(arm='A1', request=4, field='answer'))
        rows = result['metrics']['arms']['A1']['rows']
        self.assertEqual([rows[i]['correct'] for i in fixture.APPEND_ROWS], [True, False, False])

    def test_wrong_terminal_is_difference(self):
        self.rows[0]['stop_id'] = 248044
        self.assertEqual(self.check()['difference']['field'], 'terminal')

    def test_bad_cursor_cache_or_telemetry_rejected(self):
        for ordinal, field, value in ((1, 'committed', 1), (10, 'reused', 0), (11, 'reused', 8),
                                      (12, 'restored_bytes', 0), (13, 'cache_bytes', 1),
                                      (9, 'gdn_mode', 'device'), (0, 'elapsed_ns', True),
                                      (10, 'restore_ns', 0)):
            with self.subTest(ordinal=ordinal, field=field):
                original = self.rows[ordinal]['session'][field]
                self.rows[ordinal]['session'][field] = value
                with self.assertRaises(ValueError):
                    self.check()
                self.rows[ordinal]['session'][field] = original

    def test_forged_decoding_and_framing_rejected(self):
        self.rows[0]['text'] = 'wrong'
        with self.assertRaises(ValueError):
            self.check()
        data = bundle(self.rows)['output']
        for bad in (data[:-1], data + b'{}\n', data.replace(b'"text":', b'"text":"x","text":', 1)):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                oracle._rows({'output': bad})

    def test_length_tail_is_consumed_on_append(self):
        row = self.rows[0]
        row['ids'] = [self.tokens.ids['wrong']] * 8
        row['text'] = self.ref.decode(row['ids'])
        row['completion_tokens'] = 8
        row['finish_reason'] = 'length'
        row['stop_id'] = None
        row['session']['committed'] = 32768 + 7
        row['session']['pending'] = row['ids'][-1]
        self.rows[1]['session']['committed'] = 32768 + 8 + 3 + 1
        self.assertEqual(self.check()['difference']['request'], 0)
        self.rows[1]['session']['committed'] -= 1
        with self.assertRaises(ValueError):
            self.check()


if __name__ == '__main__':
    unittest.main()
