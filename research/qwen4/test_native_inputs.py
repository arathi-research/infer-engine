"""Synthetic token fragments and STRP permutations; no pack, generation or grading."""
import json
import unittest

import deep256_static_residency as placement
import native_boundary as boundary
import native_coding as coding
import native_inputs as inputs
import run_native_smoke as smoke


_MARKER = 'ab0123fed456'
_RANKS = [layer * 256 + expert for expert in reversed(range(256)) for layer in range(40)]
_PROFILE = placement.encode_profile(_RANKS)
_BINARIES = dict(reference='b' * 64, native='c' * 64)


class Fragments:
    # Deliberately non-unique decodings. Reset and length must preserve actual IDs.
    def __init__(self, repair_size=1):
        self.repair_size = repair_size
        self.prompts = {}
        self.parts = {0: '', 1: 'The sum', 2: ' is 42', 3: 'The sum', 4: _MARKER[:6], 5: _MARKER[6:],
                      6: 'reply', 7: ' is 41', 8: _MARKER.upper()}

    def render(self, request):
        text = 'user: ' + request['prompt']
        token = self.prompts.setdefault(text, 100 + len(self.prompts))
        self.parts[token] = text
        size = self.repair_size if request['max_tokens'] > 24 else 1
        return text, [token] + [0] * (size - 1)

    def decode(self, ids):
        return ''.join(self.parts[token] for token in ids)


def _plan(reference, **changes):
    fields = dict(source='a' * 40, binaries=_BINARIES, model='d' * 64, profile=_PROFILE, marker=_MARKER)
    fields.update(changes)
    return inputs.make_plan(**fields, reference=reference)


class Inputs(unittest.TestCase):
    def setUp(self):
        self.reference = Fragments()
        self.plan = _plan(self.reference)

    def test_exact_batch_and_arm_bindings(self):
        first, marker, repeat, capped, repair = self.plan['requests']
        self.assertEqual(first, dict(prompt=smoke.CASES[0][0], max_tokens=24))
        self.assertEqual(first, repeat)
        self.assertEqual(capped, dict(first, max_tokens=1))
        self.assertEqual(marker['max_tokens'], 24)
        self.assertEqual(marker['prompt'].count(_MARKER), 1)
        self.assertEqual(repair, coding.prepare(*coding.CASE))
        specs = self.plan['specs']
        self.assertEqual(tuple(specs), ('A1', 'B1', 'B2', 'A2'))
        self.assertEqual(len({boundary.binding_id(spec) for spec in specs.values()}), 4)
        for arm, spec in specs.items():
            self.assertEqual(spec['binary'], _BINARIES['reference' if arm[0] == 'A' else 'native'])
            selected = {i * 256 + e for i, layer in enumerate(spec['residency']) for e in layer}
            self.assertEqual(selected, set(_RANKS[:4096]))
        saved = json.loads(json.dumps(self.plan, sort_keys=True))
        self.assertIsNone(inputs.check_plan(saved, _PROFILE, self.reference))

    def test_invalid_identities_and_inverse_rank(self):
        for fields in (dict(source='a' * 39), dict(model='B' * 64), dict(marker='DEADbeefcafe'),
                       dict(marker=_MARKER + '\n'), dict(marker=123456789012),
                       dict(binaries=dict(_BINARIES, native=_BINARIES['reference'])),
                       dict(binaries=dict(_BINARIES, extra='e' * 64)), dict(binaries=dict(native='c' * 64)),
                       dict(profile=_PROFILE[:-1] + b'\xff'), dict(profile=bytearray(_PROFILE))):
            with self.subTest(field=next(iter(fields))), self.assertRaises(ValueError):
                _plan(self.reference, **fields)

    def test_full_profile_and_exact_plan_types_are_bound(self):
        ranks = _RANKS.copy()
        ranks[-2:] = reversed(ranks[-2:])  # Same resident set; different full profile.
        with self.assertRaises(ValueError):
            inputs.check_plan(self.plan, placement.encode_profile(ranks), self.reference)
        for path, replacement in ((('requests', 3, 'max_tokens'), True), (('requests', 4, 'prompt'), 'feedback'),
                                  (('specs', 'A1', 'requests', 0, 'prompt_ids', 0), 100.0),
                                  (('specs', 'B1', 'residency', 0, 0), 255.0),
                                  (('specs', 'B2'), self.plan['specs']['B1']), (('grade',), True)):
            changed = json.loads(json.dumps(self.plan))
            target = changed
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                inputs.check_plan(changed, _PROFILE, self.reference)

    def test_head_budget_includes_entire_repair_allowance(self):
        remaining = 8192 - 4 - sum(request['max_tokens'] for request in self.plan['requests'])
        exact = _plan(Fragments(remaining))
        self.assertEqual(len(exact['specs']['B2']['requests'][-1]['prompt_ids']), remaining)
        with self.assertRaises(ValueError):
            _plan(Fragments(remaining + 1))

    def rows(self, repair):
        def row(index, ids):
            request = self.plan['specs']['A1']['requests'][index]
            limited = len(ids) == request['max_tokens']
            return dict(text=self.reference.decode(ids), ids=ids, prompt_tokens=len(request['prompt_ids']),
                        completion_tokens=len(ids), finish_reason='length' if limited else 'stop',
                        stop_id=None if limited else 248046)
        return [row(i, ids) for i, ids in enumerate(([1, 2], [4, 5], [1, 2], [1], repair))]

    def test_natural_stopped_and_capped_repair(self):
        cap = self.plan['requests'][4]['max_tokens']
        for repair in ([6], [6] * cap):
            self.assertIsNone(inputs.check_controls(self.plan, self.rows(repair), self.reference))
        for repair in ([6] * (cap + 1), [6, 4, 5], [8]):
            with self.assertRaises(ValueError):
                inputs.check_controls(self.plan, self.rows(repair), self.reference)

    def test_wrong_controls_even_with_consistent_decoding(self):
        for index, fields in ((0, dict(ids=[1, 7], text='The sum is 41')), (0, dict(stop_id=248044)),
                              (1, dict(ids=[5, 4], text=_MARKER[6:] + _MARKER[:6])), (1, dict(stop_id=248046.0)),
                              (2, dict(ids=[3, 2])), (3, dict(ids=[3])), (3, dict(ids=[True])),
                              (3, dict(finish_reason='stop', stop_id=248046)), (3, dict(prompt_tokens=True)),
                              (4, dict(text='altered')), (4, dict(stop_id=248044)), (4, dict(ids=[248046])),
                              (4, dict(finish_reason='length', stop_id=None))):
            rows = self.rows([6])
            rows[index].update(fields)
            with self.subTest(index=index, fields=fields), self.assertRaises(ValueError):
                inputs.check_controls(self.plan, rows, self.reference)


if __name__ == '__main__':
    unittest.main()
