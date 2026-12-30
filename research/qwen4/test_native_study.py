"""CPU-only N3 study wire fixtures. No GPU, tokenizer pack or grading sandbox."""

import json
from struct import pack, pack_into
import unittest

import native_inputs as inputs
import native_study as study
from test_native_inputs import Fragments, _plan


_BINDINGS = {arm: f'{i:064x}' for i, arm in enumerate(inputs.ORDER, 1)}
_SCORE_BYTES = 248320 * 4
_STOP = 248046


class Reference(Fragments):
    def render(self, request):
        text, ids = super().render(request)
        return text, ids + [0] * max(0, 9 - len(ids))


def _jsonl(rows):
    return b''.join(json.dumps(row).encode() + b'\n' for row in rows)


def _capture(plan, reference, arm, answers):
    spec = plan['specs'][arm]
    misses = '0000010002000300'
    route = ''.join(''.join(f'{expert:02x}01' for expert in layer[:4]) + misses
                    for layer in spec['residency'])
    batched = arm[0] == 'B'
    rows, records = [], []
    for i, (request, ids) in enumerate(zip(spec['requests'], answers, strict=True)):
        prompt, limit = len(request['prompt_ids']), request['max_tokens']
        stopped = len(ids) != limit
        picks = ids + [_STOP] if stopped else ids
        rows.append(dict(text=reference.decode(ids), ids=ids, prompt_tokens=prompt, completion_tokens=len(ids),
                         finish_reason='stop' if stopped else 'length', stop_id=_STOP if stopped else None))
        tokens = prompt - 1 if batched else 0
        chunks = (tokens + 2047) // 2048
        records.append(dict(binding=_BINDINGS[arm], generation=i + 1, mode='batched' if batched else 'verifier',
                            slots=4096, prompt=prompt, limit=limit,
                            prefix=dict(tokens=tokens, chunks=chunks, resident=100 * chunks, streamed=5 * chunks,
                                        cpu=0, readings=0),
                            windows=(1 if batched else (prompt + 7) // 8) + len(picks) - 1,
                            picks=picks, routes=route * len(picks), committed=prompt + len(picks) - 1,
                            pending=-1 if stopped else picks[-1], prefill_ns=110 if arm == 'A2' else 100,
                            total_ns=180, free_mib=2048))
    return dict(output=_jsonl(rows), study=_jsonl(records))


def _change_scores(data, row, token, value):
    offset = row * _SCORE_BYTES + token * 4
    view = memoryview(data)
    return b''.join((view[:offset], pack('<f', value), view[offset + 4:]))


def _change_row(files, field, index=0, **changes):
    rows = [json.loads(row) for row in files[field].splitlines()]
    rows[index].update(changes)
    return dict(files, **{field: _jsonl(rows)})


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = Reference(repair_size=2050)
        cls.plan = _plan(cls.reference)
        cls.answers = [[1, 2], [4, 5], [1, 2], [1], [6, 2]]
        scores = bytearray(len(cls.answers) * _SCORE_BYTES)
        for i, ids in enumerate(cls.answers):
            pack_into('<f', scores, i * _SCORE_BYTES + ids[0] * 4, 10.)
        cls.logits = bytes(scores)
        cls.bundles = {arm: dict(_capture(cls.plan, cls.reference, arm, cls.answers), logits=cls.logits)
                       for arm in inputs.ORDER}

    def check(self, bundles, **kwargs):
        return study.check(self.plan, bundles, kwargs.pop('bindings', _BINDINGS), self.reference, **kwargs)

    def test_partial_and_complete_matched_controls_do_not_grade_implicitly(self):
        prefix = {arm: self.bundles[arm] for arm in inputs.ORDER[:2]}
        incomplete = self.check(prefix, grade=True)
        self.assertIsNone(incomplete['difference'])
        self.assertIsNone(incomplete['coding'])
        self.assertEqual(incomplete['metrics']['timing_drift'], {})
        result = self.check(self.bundles)
        self.assertIsNone(result['difference'])
        self.assertIsNone(result['coding'])
        self.assertFalse(result['timing'])
        self.assertFalse(result['deployment'])
        self.assertEqual(result['metrics']['timing_drift'], {'A': .1, 'B': 0.})
        self.assertEqual(result['metrics']['max_relative_l1'], 0.)
        with self.assertRaisesRegex(ValueError, 'authentic project tokenizer'):
            self.check(self.bundles, grade=True)

    def test_emitted_repair_id_alias_is_a_well_formed_negative_and_ungraded(self):
        # B uses an equivalent spelling of the second repair token; neither
        # detached text nor safe-looking agreement in decoded bytes may hide it.
        changed = self.answers[:-1] + [[6, 3]]
        control = self.answers[:-1] + [[6, 1]]
        bundles = {arm: dict(_capture(self.plan, self.reference, arm, changed if arm[0] == 'B' else control),
                             logits=self.logits) for arm in inputs.ORDER}
        result = self.check(bundles, grade=True)
        self.assertIsNone(result['coding'])
        self.assertEqual(result['difference'], dict(left='A1', right='B1', control_request=4, request=4,
                                                    position=2050, field='picks'))

    def test_valid_different_native_stop_is_a_repair_difference(self):
        changed = _change_row(self.bundles['B1'], 'output', 4, stop_id=248044)
        changed = _change_row(changed, 'study', 4, picks=[6, 2, 248044])
        result = self.check({'A1': self.bundles['A1'], 'B1': changed})
        self.assertEqual(result['difference'], dict(left='A1', right='B1', control_request=4, request=4,
                                                    position=2051, field='picks'))
        self.assertIsNone(result['coding'])

    def test_relative_l1_gate_with_unchanged_argmax_and_stable_flanks(self):
        for offset, field in ((.0625, None), (.125, 'relative_l1')):
            with self.subTest(offset=offset):
                changed = _change_scores(self.logits, 4, 0, offset)
                bundles = dict(self.bundles, B1=dict(self.bundles['B1'], logits=changed),
                               B2=dict(self.bundles['B2'], logits=changed))
                result = self.check(bundles)
                self.assertEqual(result['difference']['field'] if result['difference'] else None, field)
                self.assertAlmostEqual(result['metrics']['max_relative_l1'], offset / 10)
                self.assertAlmostEqual(result['metrics']['max_relative_rms'], offset / 10)

    def test_same_path_repeat_is_bit_exact_even_for_signed_zero(self):
        changed = _change_scores(self.logits, 4, 0, -0.)
        result = self.check(dict(self.bundles, A2=dict(self.bundles['A2'], logits=changed)))
        self.assertEqual(result['difference']['field'], 'logits')
        self.assertEqual(result['difference']['right'], 'A2')
        self.assertEqual(result['metrics']['max_relative_l1'], 0.)

    def test_reset_requires_prompt_end_logits_and_same_path_routes(self):
        a1 = self.bundles['A1']
        changed = _change_scores(self.logits, 3, 0, .0625)
        result = self.check({'A1': dict(a1, logits=changed)})
        self.assertEqual(result['difference'], dict(left='A1', right='A1', control_request=0, request=3,
                                                    position=8, field='logits'))
        routes = json.loads(a1['study'].splitlines()[4])['routes']
        # Swapping two routes in the second row preserves route validity but
        # changes precisely one matched-history witness.
        at = 40 * 8 * 4
        swapped = routes[:at] + routes[at + 4:at + 8] + routes[at:at + 4] + routes[at + 8:]
        a2 = _change_row(self.bundles['A2'], 'study', 4, routes=swapped)
        result = self.check(dict(self.bundles, A2=a2))
        self.assertEqual(result['difference'], dict(left='A1', right='A2', control_request=4, request=4,
                                                    position=2050, field='routes'))

    def test_malformed_terminal_controls_and_units(self):
        a1 = self.bundles['A1']
        for file, index, changed in (
            ('output', 0, dict(text='The sum is 41')),
            ('output', 0, dict(finish_reason='length', stop_id=None)),
            ('output', 1, dict(completion_tokens=True)),
            ('output', 2, dict(ids=[3, 2])),  # decode-equivalent but not reset-equivalent
            ('output', 3, dict(stop_id=_STOP)),
            ('study', 0, dict(binding=_BINDINGS['B1'])),
            ('study', 0, dict(mode='batched')),
            ('study', 1, dict(generation=1)),
            ('study', 0, dict(slots=4095)),
            ('study', 0, dict(limit=23)),
            ('study', 0, dict(windows=3)),
            ('study', 0, dict(prefill_ns=181)),
            ('study', 0, dict(free_mib=1535)),
            ('study', 0, dict(picks=[1, 2, 248044])),
            ('study', 0, dict(pending=None)),
            ('study', 3, dict(committed=10)),
            ('study', 3, dict(pending=-1)),
        ):
            with self.subTest(index=index, changed=changed), self.assertRaises(ValueError):
                self.check({'A1': _change_row(a1, file, index, **changed)})

    def test_malformed_routes_prefix_and_logits(self):
        a1, b1 = self.bundles['A1'], self.bundles['B1']
        routes = json.loads(a1['study'].splitlines()[0])['routes']
        for bad in (routes[:-4], routes[:2] + '00' + routes[4:], routes[:4] + routes[:4] + routes[8:],
                    routes.upper()):
            with self.subTest(reason='route'), self.assertRaises(ValueError):
                self.check({'A1': _change_row(a1, 'study', routes=bad)})
        prefix = json.loads(b1['study'].splitlines()[4])['prefix']
        for changed in (dict(tokens=2050), dict(chunks=1), dict(cpu=1), dict(readings=1),
                        dict(resident=-1), dict(resident=0, streamed=0)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.check({'A1': a1, 'B1': _change_row(b1, 'study', 4, prefix=dict(prefix, **changed))})
        with self.assertRaises(ValueError):
            self.check({'A1': _change_row(a1, 'study', prefix=dict(prefix, tokens=0, chunks=0))})
        for value in (float('nan'), float('inf'), 10., 11.):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.check({'A1': dict(a1, logits=_change_scores(self.logits, 0, 0, value))})
        with self.assertRaises(ValueError):
            self.check({'A1': dict(a1, logits=self.logits[:-4])})

    def test_framing_inventory_and_binding_are_required(self):
        a1 = self.bundles['A1']
        for bundles in ({}, {'B1': self.bundles['B1']}, {'A1': a1, 'A2': self.bundles['A2']},
                        {'A1': dict(a1, study=a1['study'][:-1])},
                        {'A1': dict(a1, output=b'{"text":"bad",' + a1['output'][1:])}):
            with self.subTest(arms=tuple(bundles)), self.assertRaises(ValueError):
                self.check(bundles)
        for bindings in ({'A1': _BINDINGS['A1']}, dict(_BINDINGS, B1=_BINDINGS['A1'])):
            with self.assertRaises(ValueError):
                self.check({'A1': a1}, bindings=bindings)


if __name__ == '__main__':
    unittest.main()
