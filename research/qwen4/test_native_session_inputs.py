"""Portable checks of the session fixture, without a pack, binary or grading."""
import json
import unittest

import native_coding as coding
import native_inputs as native
import native_session_inputs as inputs

_MARKER = 'ab0123fed456'
_MARKER_PROMPT = 'Reply with only this exact code, without punctuation or explanation: ' + _MARKER
_SCOPE = ('owner', 'workspace', 'revision', 'share', 'generation')


def _scope(row):
    return tuple(row[key] for key in _SCOPE)


class Fragments:
    def __init__(self, *, repair_size=1036, early_marker=False):
        self.repair = coding.prepare(*coding.CASE)
        self.repair_size = repair_size
        self.early_marker = early_marker
        self.parts = {0: '', 1: ' ', 2: native._ARITHMETIC, 3: _MARKER_PROMPT, 4: self.repair['prompt'],
                      5: ' + ', 6: ' sum'}

    def render(self, request):
        if request['prompt'] == native._ARITHMETIC:
            ids = [1] * 8 + [2]
        elif request['prompt'] == _MARKER_PROMPT:
            ids = [3] + [1] * 8 if self.early_marker else [1] * 8 + [3]
        elif request['prompt'] == self.repair['prompt']:
            ids = [1] * 8 + [0] * (self.repair_size - 9) + [4]
        else:
            raise AssertionError('unexpected chat input')
        return self.decode(ids), ids

    def raw(self, text):
        return [{' + ': 5, ' sum': 6}[text]]

    def decode(self, ids):
        return ''.join(self.parts[token] for token in ids)


def _previous(reference):
    arithmetic = dict(prompt=native._ARITHMETIC, max_tokens=24)
    requests = [arithmetic, dict(prompt=_MARKER_PROMPT, max_tokens=24), arithmetic,
                dict(arithmetic, max_tokens=1), reference.repair]
    return dict(marker=_MARKER, requests=requests, specs={
        arm: dict(requests=[dict(prompt_ids=reference.render(row)[1], max_tokens=row['max_tokens'])
                            for row in requests]) for arm in native.ORDER})


class SessionInputs(unittest.TestCase):
    def test_scoped_panel_and_continuations(self):
        ref = Fragments()
        plan = inputs.make_plan(_previous(ref), ref)
        a, b = (plan['requests'][key] for key in ('A', 'B'))
        self.assertEqual(len(a), inputs.NROWS)
        self.assertEqual([row['op'] for row in a],
                         ['split'] * 5 + ['reset', 'replay', 'reset', 'replay', 'split', 'split', 'split', 'reset'])
        self.assertEqual([row['op'] for row in b],
                         ['restore', 'reuse', 'reuse', 'reuse', 'reuse', 'reset', 'append', 'reset', 'append',
                          'reuse', 'save', 'reuse', 'reset'])
        for control, candidate in zip(a, b, strict=True):
            self.assertEqual(dict(control, op=candidate['op']), candidate)
        self.assertEqual([row['cut'] for row in b], [8, 8, 8, 8, 8, 0, 0, 0, 0, 8, 960, 960, 0])

        for index in (1, 3, 9):
            self.assertEqual(_scope(b[0]), _scope(b[index]))
            self.assertNotEqual(b[0]['branch'], b[index]['branch'])
        self.assertEqual(b[1], b[3])
        self.assertNotEqual(b[2]['share'], b[0]['share'])
        self.assertNotEqual(b[2]['revision'], b[0]['revision'])
        self.assertNotEqual(b[2]['branch'], b[1]['branch'])
        self.assertEqual(b[4], dict(b[1], revision=b[4]['revision']))
        self.assertNotEqual(b[4]['revision'], b[1]['revision'])
        self.assertEqual(_scope(b[10]), _scope(b[11]))
        self.assertNotEqual(b[10]['share'], b[0]['share'])
        self.assertNotEqual(b[10]['share'], b[2]['share'])
        self.assertNotEqual(b[10]['branch'], b[11]['branch'])
        self.assertEqual(b[10]['prompt'], ref.repair['prompt'])
        self.assertEqual(b[10]['prompt'], b[11]['prompt'])
        self.assertEqual([i for i, row in enumerate(b) if _MARKER in row['prompt']], [2])

        self.assertEqual(set(plan['specs']), set(native.ORDER))
        for spec in plan['specs'].values():
            rows = spec['requests']
            for i, text, token in ((6, ' + ', 5), (8, ' sum', 6)):
                self.assertEqual(_scope(b[i]), _scope(b[i - 1]))
                self.assertEqual(b[i]['branch'], b[i - 1]['branch'])
                self.assertEqual(b[i]['prompt'], text)
                self.assertEqual(rows[i], dict(prompt_ids=[token], max_tokens=8))
            self.assertEqual(rows[7], dict(rows[5], max_tokens=1))

    def test_rejects_changed_previous_controls(self):
        ref = Fragments()
        prior = _previous(ref)
        prior['requests'][4] = dict(prior['requests'][4], max_tokens=1)
        with self.assertRaisesRegex(ValueError, 'inherited session controls'):
            inputs.make_plan(prior, ref)
        prior = _previous(ref)
        prior['specs']['B2']['requests'][0]['prompt_ids'][0] = True
        with self.assertRaisesRegex(ValueError, 'inherited session tokens'):
            inputs.make_plan(prior, ref)

    def test_refuses_marker_in_cut_or_missing_library_suffix(self):
        for ref, reason in ((Fragments(early_marker=True), 'control tokens'),
                            (Fragments(repair_size=960), 'cut has no suffix')):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                inputs.make_plan(_previous(ref), ref)

    def test_rebuild_detects_scope_token_and_resume_drift(self):
        ref = Fragments()
        saved = json.dumps(inputs.make_plan(_previous(ref), ref))
        inputs.check_plan(json.loads(saved), ref)
        for arm, row, field, value in (('B', 1, 'branch', 'arithmetic-seed'), ('B', 2, 'share', 'arithmetic'),
                                       ('A', 6, 'op', 'append'), ('B', 8, 'generation', True),
                                       ('B', 11, 'cut', 8)):
            with self.subTest(arm=arm, row=row, field=field):
                changed = json.loads(saved)
                changed['requests'][arm][row][field] = value
                with self.assertRaisesRegex(ValueError, 'plan drift'):
                    inputs.check_plan(changed, ref)
        changed = json.loads(saved)
        changed['specs']['A2']['requests'][6]['prompt_ids'] = [6]
        with self.assertRaisesRegex(ValueError, 'plan drift'):
            inputs.check_plan(changed, ref)

    def test_host_preflight_rejects_unpinned_renderer(self):
        ref = Fragments()
        plan = inputs.make_plan(_previous(ref), ref)
        with self.assertRaisesRegex(ValueError, 'official session renderer'):
            inputs.preflight(plan, ref, None, 'a' * 64, None)


if __name__ == '__main__':
    unittest.main()
