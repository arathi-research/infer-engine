import copy
import json
import unittest

import native_boundary as boundary


ROUTE = '00000101000201030004010500060107'


def spec():
    return {'source': 'a' * 40, 'binary': 'b' * 64, 'model': 'c' * 64,
            'policy': 'd' * 64, 'context': 20,
            'residency': [[1, 3, 5, 7] for _ in range(40)],
            'requests': [{'prompt_ids': [1, 2, 3, 4, 5, 6, 7, 8, 9, 248044],
                          'max_tokens': 3}]}


def receipt(s, stop=None):
    prompt = s['requests'][0]['prompt_ids']
    records = [{'event': 'open', 'version': 1, 'binding': boundary.binding_id(s), 'ns': 1},
               {'event': 'begin', 'generation': 1, 'context': 20, 'max_tokens': 3,
                'prompt_tokens': 10, 'ns': 2}]
    def window(position, inputs, picks):
        width = len(inputs)
        records.append({'event': 'window', 'generation': 1,
                        'phase': 'prompt' if position < len(prompt) else 'decode',
                        'position': position, 'width': width, 'inputs': inputs,
                        'picks': picks, 'commit': width, 'routes': ROUTE * (40 * width),
                        'ns': len(records) + 1})
    window(0, prompt[:8], list(range(2, 10)))
    window(8, prompt[8:], [10, stop if stop is not None else 10])
    ids = []
    if stop is None:
        window(10, [10], [11])
        window(11, [11], [12])
        ids = [10, 11, 12]
    records.append({'event': 'fence', 'generation': 1, 'committed': 10 if stop else 12,
                    'pending': None if stop else 12, 'finish_reason': 'stop' if stop else 'length',
                    'stop_id': stop, 'ns': len(records) + 1})
    records.append({'event': 'close', 'requests': 1, 'ns': len(records) + 1})
    row = {'text': 'opaque', 'ids': ids, 'prompt_tokens': 10, 'completion_tokens': len(ids),
           'finish_reason': 'stop' if stop else 'length', 'stop_id': stop}
    return records, [row]


def encode(records):
    return b''.join(json.dumps(record, separators=(',', ':')).encode('ascii') + b'\n'
                    for record in records)


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        self.s = spec()
        self.records, self.rows = receipt(self.s)

    def validate(self, records=None, rows=None, s=None):
        return boundary.validate_trace(s or self.s, encode(self.records if records is None else records),
                                       self.rows if rows is None else rows)

    def test_golden_binding_and_history(self):
        self.assertEqual(boundary.binding_id(self.s),
                         '90cd98b0996dd15301a40c1bcc2b115ffa33b09714156b44711abca241aeda84')
        history = self.validate()
        self.assertEqual([w['position'] for w in history[0]], [0, 8, 10, 11])
        self.assertIsNone(boundary.compare_equal_history(history, history))

    def test_digest_and_empty_batch(self):
        import hashlib
        payload = {'z': [1, 'é'], 'a': True}
        expected = hashlib.sha256(b'{"a":true,"z":[1,"\\u00e9"]}').hexdigest()
        self.assertEqual(boundary.digest(payload), expected)
        empty = copy.deepcopy(self.s)
        empty['requests'] = []
        with self.assertRaises(ValueError):
            boundary.binding_id(empty)
        records = [
            {'event': 'open', 'version': 1, 'binding': boundary.digest(empty), 'ns': 1},
            {'event': 'close', 'requests': 0, 'ns': 2},
        ]
        with self.assertRaises(ValueError):
            boundary.validate_trace(empty, encode(records), [])
        with self.assertRaises(ValueError):
            boundary.validate_trace(self.s, b'', self.rows)

    def test_stop_ids_and_cap_precedence(self):
        for stop in (248044, 248046):
            records, rows = receipt(self.s, stop)
            self.assertEqual(len(self.validate(records, rows)[0]), 2)
        records, rows = copy.deepcopy(self.records), copy.deepcopy(self.rows)
        records[5]['picks'] = [248046]
        records[6].update(pending=None, committed=12, finish_reason='stop', stop_id=248046)
        rows[0].update(ids=[10, 11], completion_tokens=2, finish_reason='stop', stop_id=248046)
        self.validate(records, rows)

    def test_context_limit_and_length_tie(self):
        for context, reason in ((12, 'context'), (13, 'length')):
            s = copy.deepcopy(self.s)
            s['context'] = context
            records, rows = receipt(self.s)
            records[0]['binding'] = boundary.binding_id(s)
            records[1]['context'] = context
            if context == 12:
                del records[5]
                records[5].update(committed=11, pending=11, finish_reason=reason)
                rows[0].update(ids=[10, 11], completion_tokens=2, finish_reason=reason)
            self.validate(records, rows, s)

    def test_reset_generation_and_no_interleaving(self):
        s = copy.deepcopy(self.s)
        s['requests'].append(copy.deepcopy(s['requests'][0]))
        first, rows = receipt(self.s)
        second = copy.deepcopy(first[1:-1])
        for record in second:
            record['generation'] = 2
            record['ns'] += 20
        records = copy.deepcopy(first[:-1]) + second + [
            {'event': 'close', 'requests': 2, 'ns': 40}]
        records[0]['binding'] = boundary.binding_id(s)
        rows = rows * 2
        self.assertEqual(len(self.validate(records, rows, s)), 2)
        for index in (7, 8, 12):
            bad = copy.deepcopy(records)
            bad[index]['generation'] = 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.validate(bad, rows, s)
        bad = copy.deepcopy(records)
        bad[8]['inputs'][0] = 10
        with self.assertRaises(ValueError):
            self.validate(bad, rows, s)

    def test_reject_bad_record_fields_and_types(self):
        cases = [(1, 'generation', True), (1, 'prompt_tokens', 9),
                 (2, 'width', True), (2, 'commit', 7), (2, 'position', 1),
                 (2, 'phase', 'decode'), (2, 'generation', 2),
                 (2, 'inputs', [True] + list(range(2, 9))),
                 (2, 'picks', [248320] * 8), (6, 'pending', 11),
                 (6, 'committed', 11), (6, 'stop_id', False),
                 (7, 'requests', True)]
        for index, key, value in cases:
            with self.subTest(index=index, key=key):
                records = copy.deepcopy(self.records)
                records[index][key] = value
                with self.assertRaises(ValueError):
                    self.validate(records)
        for index in range(len(self.records)):
            records = copy.deepcopy(self.records)
            del records[index]
            with self.subTest(missing=index), self.assertRaises(ValueError):
                self.validate(records)
        records = copy.deepcopy(self.records)
        records[2], records[3] = records[3], records[2]
        with self.assertRaises(ValueError):
            self.validate(records)
        records = copy.deepcopy(self.records)
        records[2]['extra'] = 1
        with self.assertRaises(ValueError):
            self.validate(records)
        records = copy.deepcopy(self.records)
        del records[2]['picks']
        with self.assertRaises(ValueError):
            self.validate(records)

    def test_framing_duplicates_and_limits(self):
        data = encode(self.records)
        invalid = [data[:-1], data + b'\n', data.replace(b'"version":1', b'"version":1,"version":1', 1),
                   data.replace(b'"ns":1', b'"ns":NaN', 1), data.replace(b'\n', b'\r\n', 1),
                   b'x' * (32 * 1024 * 1024 + 1), b' ' * 16384 + b'\n']
        for value in invalid:
            with self.subTest(prefix=value[:30]), self.assertRaises(ValueError):
                boundary.validate_trace(self.s, value, self.rows)
        records = copy.deepcopy(self.records)
        records[3]['ns'] = 0
        with self.assertRaises(ValueError):
            self.validate(records)

    def test_reject_split_prompt_window(self):
        records = copy.deepcopy(self.records)
        original = records[2]
        first = copy.deepcopy(original)
        second = copy.deepcopy(original)
        first.update(width=4, commit=4, inputs=original['inputs'][:4],
                     picks=original['picks'][:4], routes=ROUTE * (40 * 4))
        second.update(position=4, width=4, commit=4, inputs=original['inputs'][4:],
                      picks=original['picks'][4:], routes=ROUTE * (40 * 4))
        records[2:3] = [first, second]
        with self.assertRaises(ValueError):
            self.validate(records)

    def test_first_divergence_prompt_vs_decode(self):
        histories = []
        for prompt_length, cap in ((8, 2), (9, 1)):
            s = copy.deepcopy(self.s)
            s['requests'] = [{'prompt_ids': list(range(1, prompt_length + 1)),
                              'max_tokens': cap}]
            records = [
                {'event': 'open', 'version': 1, 'binding': boundary.binding_id(s), 'ns': 1},
                {'event': 'begin', 'generation': 1, 'context': 20, 'max_tokens': cap,
                 'prompt_tokens': prompt_length, 'ns': 2},
                {'event': 'window', 'generation': 1, 'phase': 'prompt', 'position': 0,
                 'width': 8, 'inputs': list(range(1, 9)), 'picks': list(range(2, 10)),
                 'commit': 8, 'routes': ROUTE * (40 * 8), 'ns': 3},
                {'event': 'window', 'generation': 1,
                 'phase': 'decode' if prompt_length == 8 else 'prompt', 'position': 8,
                 'width': 1, 'inputs': [9], 'picks': [10], 'commit': 1,
                 'routes': ROUTE * 40, 'ns': 4},
                {'event': 'fence', 'generation': 1, 'committed': 9, 'pending': 10,
                 'finish_reason': 'length', 'stop_id': None, 'ns': 5},
                {'event': 'close', 'requests': 1, 'ns': 6},
            ]
            ids = [9, 10] if prompt_length == 8 else [10]
            rows = [{'text': '', 'ids': ids, 'prompt_tokens': prompt_length,
                     'completion_tokens': len(ids), 'finish_reason': 'length', 'stop_id': None}]
            histories.append(self.validate(records, rows, s))
        self.assertEqual(boundary.compare_equal_history(*histories),
                         {'request': 0, 'position': 8, 'field': 'requests'})

    def test_routes_history_and_output_integrity(self):
        cases = [(2, 'routes', '0000' * (8 * 40 * 8)),
                 (2, 'routes', '0200' + self.records[2]['routes'][4:]),
                 (2, 'routes', '0001' + self.records[2]['routes'][4:]),
                 (2, 'routes', self.records[2]['routes'][:-1]),
                 (4, 'inputs', [11]), (3, 'inputs', [9, 10]),
                 (6, 'finish_reason', 'stop')]
        for index, key, value in cases:
            records = copy.deepcopy(self.records)
            records[index][key] = value
            with self.subTest(index=index, key=key), self.assertRaises(ValueError):
                self.validate(records)
        for key, value in [('ids', [10, 11, 13]), ('text', None),
                           ('completion_tokens', True), ('finish_reason', 'context'), ('stop_id', 0)]:
            rows = copy.deepcopy(self.rows)
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(rows=rows)

    def test_tampered_spec_and_binding(self):
        changes = [('source', 'A' * 40), ('context', True), ('policy', 'e' * 64),
                   ('residency', [[1, 1]] * 40)]
        for key, value in changes:
            altered = copy.deepcopy(self.s)
            altered[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(s=altered)
        altered = copy.deepcopy(self.s)
        altered['requests'][0]['prompt_ids'][0] = 2
        records = copy.deepcopy(self.records)
        records[0]['binding'] = boundary.binding_id(altered)
        with self.assertRaises(ValueError):
            self.validate(records, s=altered)
        altered = copy.deepcopy(self.s)
        altered['residency'][0].remove(1)
        records[0]['binding'] = boundary.binding_id(altered)
        with self.assertRaises(ValueError):
            self.validate(records, s=altered)

    def test_first_divergence_valid_control_data(self):
        control = self.validate()
        records = copy.deepcopy(self.records)
        records[2]['picks'][4] = 55
        candidate = self.validate(records)
        self.assertEqual(boundary.compare_equal_history(control, candidate),
                         {'request': 0, 'position': 4, 'field': 'picks'})
        records = copy.deepcopy(self.records)
        # Swap two CPU ranks in layer 2, token 3; placement and uniqueness remain valid.
        start = (2 * 8 + 3) * 32
        routes = records[2]['routes']
        words = [routes[start + i:start + i + 4] for i in range(0, 32, 4)]
        words[0], words[2] = words[2], words[0]
        records[2]['routes'] = routes[:start] + ''.join(words) + routes[start + 32:]
        candidate = self.validate(records)
        self.assertEqual(boundary.compare_equal_history(control, candidate),
                         {'request': 0, 'position': 3, 'field': 'routes'})
        records[2]['picks'][3] = 55
        candidate = self.validate(records)
        self.assertEqual(boundary.compare_equal_history(control, candidate),
                         {'request': 0, 'position': 3, 'field': 'routes'})
        records[2]['picks'][2] = 56
        candidate = self.validate(records)
        self.assertEqual(boundary.compare_equal_history(control, candidate),
                         {'request': 0, 'position': 2, 'field': 'picks'})
        self.assertEqual(boundary.compare_equal_history(control, []),
                         {'request': 0, 'position': 0, 'field': 'requests'})
        records = copy.deepcopy(self.records)
        for record in records:
            record['ns'] += 100
        self.assertIsNone(boundary.compare_equal_history(control, self.validate(records)))


if __name__ == '__main__':
    unittest.main()
