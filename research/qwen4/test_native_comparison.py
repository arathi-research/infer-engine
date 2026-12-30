"""Fabricated transport witnesses only. No tokenizer assets, inference, or passing grade."""
from hashlib import sha256
import json
import struct
import unittest
from unittest.mock import patch

import deep256_static_residency as residency
import native_boundary as boundary
import native_comparison as comparison
import native_inputs as inputs
from test_native_boundary import encode
from test_native_coding import _capture


def _plan(profile, reference):
    return inputs.make_plan('a' * 40, {'reference': 'b' * 64, 'native': 'c' * 64},
                            'd' * 64, profile, 'f1d2c3b4a596', reference)


def _head(events):
    result = bytearray(b'NHD1' + events[0]['binding'].encode('ascii'))
    count = 0
    for event in events:
        if event['event'] != 'window':
            continue
        for i, pick in enumerate(event['picks']):
            pos = event['position'] + i
            # A deterministic fixture label, not a model logit digest. Different
            # picks can share it to exercise the equal-maxima tie case.
            label = sha256(struct.pack('<II', pos, event['inputs'][i])).digest()
            result.extend(struct.pack('<IIII32s', event['generation'], pos, pick, 14, label))
            count += 1
    return bytes(result) + struct.pack('<4sI', b'NEND', count)


def _bundles(plan, reference, answers):
    spec = plan['specs']['A1']
    cases = [(r['prompt_ids'], r['max_tokens'], ids) for r, ids in zip(spec['requests'], answers, strict=True)]
    _, trace, rows = _capture(*cases, context=spec['context'], decode=reference.decode)
    events = [json.loads(line) for line in trace.splitlines()]
    layers = [''.join(f'{expert + 256 * (expert in gpu):04x}' for expert in range(8))
              for gpu in spec['residency']]
    routes = {w: ''.join(layer * w for layer in layers) for w in range(1, 9)}
    for event in events:
        if event['event'] == 'window':
            event['routes'] = routes[event['width']]
    output = encode(rows)
    bundles = {}
    for arm in inputs.ORDER:
        events[0]['binding'] = boundary.binding_id(plan['specs'][arm])
        bundles[arm] = dict(output=output, trace=encode(events), head=_head(events))
    return bundles


def _seals(plan, bundles):
    # Synthetic test inventory, never proof of a launch or authentic owner.
    return dict(plan=boundary.digest(plan), arms={
        arm: {k: sha256(v).hexdigest() for k, v in files.items()} for arm, files in bundles.items()})


def _flip(head, generation, position):
    value = bytearray(head)
    for start in range(68, len(head) - 8, 48):
        if struct.unpack_from('<II', head, start) == (generation, position):
            value[start + 16] ^= 1
            return bytes(value)
    raise AssertionError('missing fixture position')


class _Renderer:
    def __init__(self):
        self.prompts = {}

    def render(self, request):
        text = request['prompt']
        ids = [300, *sha256(text.encode()).digest()[:9]]
        self.prompts[tuple(ids)] = text
        return text, ids

    def decode(self, ids):
        if ids and ids[0] == 300:
            return self.prompts[tuple(ids)]
        return bytes(ids).decode('ascii')


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = residency.encode_profile(list(range(residency.PAIRS)))
        cls.reference = _Renderer()
        cls.plan = _plan(cls.profile, cls.reference)
        arithmetic = list(b'The sum is 42')
        cls.answers = [arithmetic, list(cls.plan['marker'].encode()), arithmetic, arithmetic[:1], [65]]
        cls.bundles = _bundles(cls.plan, cls.reference, cls.answers)
        cls.trusted = _seals(cls.plan, cls.bundles)

    def compare(self, bundles, trusted=None):
        if trusted is None:
            trusted = _seals(self.plan, bundles)
        return comparison.compare(self.plan, trusted, bundles, profile=self.profile, reference=self.reference)

    def changed(self, **fields):
        return dict(self.bundles, B1=dict(self.bundles['B1'], **fields))

    def prefix(self, bundles, trusted=None):
        if trusted is None:
            trusted = _seals(self.plan, bundles)
        return comparison.check_prefix(self.plan, trusted, bundles,
                                       profile=self.profile, reference=self.reference)

    def test_prefix_order_and_no_grading(self):
        with patch.object(comparison.coding, 'grade', side_effect=AssertionError('premature grading')):
            for count in range(1, len(inputs.ORDER) + 1):
                bundles = {arm: self.bundles[arm] for arm in inputs.ORDER[:count]}
                self.assertIsNone(self.prefix(bundles))
            for arms in ((), ('B1',), ('A1', 'B2'), ('B1', 'A1'),
                         (*inputs.ORDER, 'B3')):
                bundles = {arm: self.bundles.get(arm, self.bundles['A1']) for arm in arms}
                with self.subTest(arms=arms), self.assertRaises(ValueError):
                    self.prefix(bundles)
            bundles = {arm: self.bundles[arm] for arm in inputs.ORDER[:2]}
            trusted = _seals(self.plan, bundles)
            trusted['arms'] = dict(reversed(trusted['arms'].items()))
            with self.assertRaises(ValueError):
                self.prefix(bundles, trusted)
            with self.assertRaises(ValueError):
                self.compare(bundles)

    def test_prefix_first_difference_and_controls(self):
        one = {'A1': dict(self.bundles['A1'],
                          head=_flip(self.bundles['A1']['head'], 3, 10))}
        self.assertEqual(self.prefix(one)['difference'],
                         dict(left='A1', right='A1', control_request=0,
                              request=2, position=10, field='head'))
        two = {arm: self.bundles[arm] for arm in inputs.ORDER[:2]}
        two['B1'] = dict(two['B1'], head=_flip(two['B1']['head'], 1, 3))
        self.assertEqual(self.prefix(two)['difference'],
                         dict(left='A1', right='B1', control_request=0,
                              request=0, position=3, field='head'))
        bad = _bundles(self.plan, self.reference,
                       [list(b'wrong'), self.answers[1], list(b'wrong'), [ord('w')], self.answers[4]])
        with self.assertRaises(ValueError):
            self.prefix({'A1': bad['A1']})

    def test_changed_reset_does_not_hide_an_earlier_wrong_answer_or_marker(self):
        for index in (0, 1):
            answers = self.answers.copy()
            answers[index] = list(b'wrong')
            files = _bundles(self.plan, self.reference, answers)['A1']
            files['head'] = _flip(files['head'], 3, 0)
            with self.subTest(earlier=index), self.assertRaisesRegex(ValueError, 'incorrect arithmetic'):
                self.prefix({'A1': files})

    def test_prefix_rejects_malformed_evidence_even_after_difference(self):
        bundles = {arm: self.bundles[arm] for arm in inputs.ORDER[:3]}
        bundles['B1'] = dict(bundles['B1'], head=_flip(bundles['B1']['head'], 1, 0))
        events = [json.loads(line) for line in bundles['B2']['trace'].splitlines()]
        events[-2]['committed'] -= 1
        bundles['B2'] = dict(bundles['B2'], trace=encode(events))
        with self.assertRaises(ValueError):
            self.prefix(bundles)
        bundles = {'A1': self.bundles['A1']}
        trusted = _seals(self.plan, bundles)
        bundles['A1'] = dict(bundles['A1'], output=bundles['A1']['output'] + b' ')
        with self.assertRaises(ValueError):
            self.prefix(bundles, trusted)

    def test_owner_inventory_precedes_comparison(self):
        a, b = self.bundles['A1'], self.bundles['B1']
        for name, value in b.items():
            with self.subTest(unsealed=name), self.assertRaises(ValueError):
                self.compare(self.changed(**{name: value + b' '}), self.trusted)
        for name in ('trace', 'head'):
            with self.subTest(reused=name), self.assertRaises(ValueError):
                self.compare(self.changed(**{name: a[name]}))
            with self.subTest(swapped=name), self.assertRaises(ValueError):
                self.compare(dict(self.changed(**{name: a[name]}), A1=dict(a, **{name: b[name]})))
        arms = self.trusted['arms']
        for trusted in (dict(self.trusted, plan='f' * 64), dict(self.trusted, verdict=True),
                        dict(self.trusted, arms=dict(reversed(arms.items()))),
                        dict(self.trusted, arms=dict(arms, A1=dict(arms['A1'], head=True))),
                        dict(self.trusted, arms=dict(arms, A2={})), dict(plan=self.trusted['plan'])):
            with self.assertRaises(ValueError):
                self.compare(self.bundles, trusted)
        for bundles in (dict(reversed(self.bundles.items())), dict(self.bundles, B3=b),
                        dict(self.bundles, A2={}), self.changed(extra=b'x'),
                        self.changed(head=bytearray(b['head']))):
            with self.assertRaises(ValueError):
                self.compare(bundles, self.trusted)
        with self.assertRaises(ValueError):
            comparison.compare(self.plan, self.trusted, self.bundles,
                               profile=self.profile[:-1], reference=self.reference)

    def test_strict_output_framing_and_types(self):
        data = self.bundles['B1']['output']
        for altered in (data[:-1], data.replace(b'\n', b'\r\n'), b'\xef\xbb\xbf' + data,
                        data.replace(b'{', b'{"ids":[],', 1), data.decode().encode('utf-16'),
                        data.replace(b'"prompt_tokens":10', b'"prompt_tokens":true', 1),
                        b' ' * (4 << 20) + data):
            with self.assertRaises(ValueError):
                self.compare(self.changed(output=altered))

    def test_invalid_head_framing_and_window_join(self):
        head = self.bundles['B1']['head']
        for altered in (b'NHD2' + head[4:], head[:4] + b'0' * 64 + head[68:], head[:-1], head + b'\0',
                        head[:-8] + b'FAIL' + head[-4:], head[:-4] + struct.pack('<I', 8193),
                        head[:68] + head[116:164] + head[68:116] + head[164:],
                        head[:68] + head[68:116] * 8193 + struct.pack('<4sI', b'NEND', 8193)):
            with self.assertRaises(ValueError):
                self.compare(self.changed(head=altered))
        for offset, value in ((0, 0), (4, 1), (8, 1), (12, 12), (48 + 12, 23)):
            altered = bytearray(head)
            struct.pack_into('<I', altered, 68 + offset, value)
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                self.compare(self.changed(head=bytes(altered)))

    def test_equal_arms_still_require_reset_and_capped_prefix(self):
        for generation, position in ((3, 10), (4, 9)):
            bundles = {k: dict(v, head=_flip(v['head'], generation, position))
                       for k, v in self.bundles.items()}
            diff = self.compare(bundles)['difference']
            self.assertEqual(diff, dict(left='A1', right='A1', control_request=0,
                                        request=generation - 1, position=position, field='head'))

    def test_causal_priority_and_earliest_position_across_arms(self):
        events = [json.loads(line) for line in self.bundles['B1']['trace'].splitlines()]
        window = events[2]
        window['picks'][4] = 77
        bundles = self.changed(trace=encode(events), head=_head(events))
        self.assertEqual(self.compare(bundles)['difference']['field'], 'picks')
        changed_head = _flip(_head(events), 1, 4)
        bundles = self.changed(trace=encode(events), head=changed_head)
        self.assertEqual(self.compare(bundles)['difference']['field'], 'head')
        route = window['routes']
        i = (39 * 8 + 4) * 32
        window['routes'] = route[:i] + route[i + 4:i + 8] + route[i:i + 4] + route[i + 8:]
        bundles = self.changed(trace=encode(events), head=changed_head)
        self.assertEqual(self.compare(bundles)['difference']['field'], 'routes')
        bundles['A2'] = dict(bundles['A2'], head=_flip(bundles['A2']['head'], 1, 3))
        self.assertEqual(self.compare(bundles), dict(
            outcome='mismatch', timing=False, deployment=False, coding=None,
            difference=dict(left='A1', right='A2', control_request=0, request=0, position=3, field='head')))

    def test_changed_stop_precedes_controls_and_no_tail_matching(self):
        short = _bundles(self.plan, self.reference, [self.answers[0][:2], *self.answers[1:]])
        diff = self.compare(dict(self.bundles, A1=short['A1']))['difference']
        self.assertEqual((diff['request'], diff['position'], diff['field']), (0, 11, 'picks'))
        files = self.bundles['B1']
        events = [json.loads(line) for line in files['trace'].splitlines()]
        rows = [json.loads(line) for line in files['output'].splitlines()]
        fence = next(i for i, event in enumerate(events) if event['event'] == 'fence')
        events[fence - 1]['picks'] = [248044]
        events[fence]['stop_id'] = rows[0]['stop_id'] = 248044
        bundles = self.changed(trace=encode(events), output=encode(rows), head=_head(events))
        diff = self.compare(bundles)['difference']
        self.assertEqual((diff['position'], diff['field']), (22, 'picks'))
        rows[-1]['text'] = 'detached'
        bundles['B1']['output'] = encode(rows)
        with self.assertRaises(ValueError):
            self.compare(bundles)

    def test_valid_difference_never_hides_malformed_later_evidence(self):
        bundles = self.changed(head=_flip(self.bundles['B1']['head'], 1, 0))
        events = [json.loads(line) for line in bundles['A2']['trace'].splitlines()]
        events[-2]['committed'] -= 1
        bundles['A2'] = dict(bundles['A2'], trace=encode(events))
        with self.assertRaises(ValueError):
            self.compare(bundles)


if __name__ == '__main__':
    unittest.main()
