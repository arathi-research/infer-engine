"""Exercise repair prompts and tokenizer parity without a model pack or device."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import deep256_project_controls as controls
import native_coding as coding
import native_inputs as native
import native_repair_inputs as inputs
import native_session_inputs as sessions
from test_native_session_inputs import Fragments as SessionFragments, _MARKER, _previous

_FRAME = '<user>\n'


def _files(domain):
    return ''.join(f'--- BEGIN PROJECT FILE: {name} ---\n{source.rstrip()}\n--- END PROJECT FILE: {name} ---\n'
                   for name, source in controls.files(domain).items())


class Fragments(SessionFragments):
    def __init__(self, *, crossing=(), unaligned=False, leak=False, wrong_ids=False):
        super().__init__()
        self.files = {domain: _files(domain) for domain in controls.suites()}
        self.crossing = crossing
        self.unaligned = unaligned
        self.leak = leak
        self.wrong_ids = wrong_ids
        self.symbols = {}

    def _id(self, part):
        if part not in self.symbols:
            self.symbols[part] = len(self.parts)
            self.parts[self.symbols[part]] = part
        return self.symbols[part]

    def render(self, request):
        if request['max_tokens'] != 512:
            return super().render(request)
        prompt = request['prompt']
        domain = next(domain for domain, files in self.files.items() if prompt.startswith(files))
        files = self.files[domain]
        prefix, rest = _FRAME + files, prompt[len(files):] + '</user><assistant>'
        if self.leak:
            rest += _MARKER.upper()
        if self.unaligned:
            return prefix + rest, [self._id(prefix + rest)]
        # The six inputs have common tokens after the footer. Make token 16
        # end exactly on the footer or merge across it into the separator.
        crossover = 1 if domain in self.crossing else 0
        parts = [prefix[:-15], *prefix[-15:-1], prefix[-1:] + rest[:crossover], *rest[crossover:]]
        ids = [self._id(part) for part in parts]
        if self.wrong_ids:
            ids[-1] = ids[-2]
        return prefix + rest, ids


def _plan(ref):
    return inputs.make_plan(sessions.make_plan(_previous(ref), ref), ref)


class RepairInputs(unittest.TestCase):
    def test_full_project_panel_is_ordered_scoped_and_unedited(self):
        ref = Fragments()
        previous = sessions.make_plan(_previous(ref), ref)
        plan = inputs.make_plan(previous, ref)
        self.assertEqual(_plan(Fragments()), plan)
        domains = [[(domain, row.primary.task.name) for row in records]
                   for domain, records in controls.suites().items()]
        self.assertEqual(inputs.CASES, (*domains[0], None, *domains[1]))
        self.assertEqual(inputs.NROWS, len(inputs.CASES))
        self.assertEqual(inputs.CACHE_MIB, 512)
        a, b = (plan['requests'][mode] for mode in ('A', 'B'))
        self.assertEqual([row['op'] for row in a], ['split'] * 6 + ['reset'] + ['split'] * 6)
        project_ops = ['save'] + ['reuse'] * 5
        self.assertEqual([row['op'] for row in b], project_ops + ['reset'] + project_ops)
        self.assertEqual(tuple(plan['specs']), native.ORDER)
        self.assertEqual(b[6], previous['requests']['B'][5])
        self.assertEqual({row['share'] for row in b}, {'library', 'telemetry', 'arithmetic'})
        self.assertEqual(len({row['branch'] for row in b}), len(b))
        for arm in native.ORDER:
            rows = plan['specs'][arm]['requests']
            self.assertEqual(len(rows), len(b))
            for i, (row, control, candidate, case) in enumerate(zip(rows, a, b, inputs.CASES, strict=True)):
                self.assertEqual(dict(control, op=candidate['op']), candidate)
                self.assertNotIn(_MARKER, ref.decode(row['prompt_ids']).lower())
                if case is None:
                    self.assertEqual(row, previous['specs'][arm]['requests'][5])
                    continue
                domain, _ = case
                expected = dict(coding.prepare(*case), max_tokens=512)
                self.assertEqual(candidate['prompt'], expected['prompt'])
                self.assertTrue(candidate['prompt'].startswith(ref.files[domain] + '\n'))
                self.assertEqual(candidate['share'], domain)
                self.assertEqual(candidate['max_tokens'], expected['max_tokens'])
                self.assertEqual(row, dict(prompt_ids=ref.render(expected)[1], max_tokens=512), i)

    def test_cut_is_maximal_even_when_token_merges_cross_file_boundary(self):
        ref = Fragments(crossing=('telemetry',))
        plan = _plan(ref)
        for start, cut, domain in ((0, 16, 'library'), (7, 8, 'telemetry')):
            with self.subTest(domain=domain):
                requests = plan['requests']['B'][start:start + 6]
                variants = [row['prompt_ids'] for row in plan['specs']['A1']['requests'][start:start + 6]]
                self.assertEqual([row['cut'] for row in requests], [cut] * 6)
                self.assertEqual(len({tuple(ids[:cut + 8]) for ids in variants}), 1)
                prefix = _FRAME + ref.files[domain]
                decoded = ref.decode(variants[0][:cut])
                self.assertTrue(prefix.startswith(decoded))
                self.assertFalse(prefix.startswith(ref.decode(variants[0][:cut + 8])))
                if domain == 'library':
                    self.assertEqual(decoded, prefix)
                suffixes = {tuple(ids[cut:]) for ids in variants}
                self.assertEqual(len(suffixes), 6)
                self.assertNotIn((), suffixes)

    def test_rejects_missing_cut_and_invalid_chat_rendering(self):
        for ref, reason in ((Fragments(unaligned=True), 'no aligned repair prefix'),
                            (Fragments(leak=True), 'invalid repair chat rendering'),
                            (Fragments(wrong_ids=True), 'invalid repair chat rendering')):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                _plan(ref)

    def test_rebuild_rejects_changed_suffix_scope_marker_and_variants(self):
        ref = Fragments()
        saved = json.dumps(_plan(ref))
        inputs.check_plan(json.loads(saved), ref)
        for arm, row, field, value in (('A', 1, 'prompt', 'different repair'),
                                       ('B', 8, 'share', 'library'), ('B', 7, 'cut', 8),
                                       ('B', 12, 'branch', inputs.CASES[7][1]), ('A', 0, 'max_tokens', 511)):
            with self.subTest(arm=arm, row=row, field=field):
                changed = json.loads(saved)
                changed['requests'][arm][row][field] = value
                with self.assertRaisesRegex(ValueError, 'repair plan drift'):
                    inputs.check_plan(changed, ref)
        changed = json.loads(saved)
        changed['marker'] = '001122334455'
        with self.assertRaisesRegex(ValueError, 'repair plan drift'):
            inputs.check_plan(changed, ref)
        for arm in native.ORDER:
            with self.subTest(arm=arm):
                changed = json.loads(saved)
                rows = changed['specs'][arm]['requests']
                rows[12]['prompt_ids'] = rows[11]['prompt_ids']
                with self.assertRaisesRegex(ValueError, 'repair plan drift'):
                    inputs.check_plan(changed, ref)

    def test_rejects_predecessor_drift_in_unused_controls_and_arms(self):
        ref = Fragments()
        saved = json.dumps(sessions.make_plan(_previous(ref), ref))
        prior = json.loads(saved)
        prior['requests']['B'][2]['revision'] = 'original'
        with self.assertRaisesRegex(ValueError, 'session plan drift'):
            inputs.make_plan(prior, ref)
        prior = json.loads(saved)
        prior['specs']['B2']['requests'][8]['prompt_ids'][0] = True
        with self.assertRaisesRegex(ValueError, 'session plan drift'):
            inputs.make_plan(prior, ref)

    def test_linked_preflight_refuses_disagreement_at_last_variant(self):
        fragments = Fragments()
        plan = _plan(fragments)
        with self.assertRaisesRegex(ValueError, 'expected official session renderer'):
            inputs.preflight(plan, fragments, None, 'a' * 64, None)
        ref = coding.Reference.__new__(coding.Reference)
        ref.render, ref.decode = fragments.render, fragments.decode
        diverge = False

        def tokenize(argv, *, pass_fds, **_):
            fd = pass_fds[1]
            prompts = json.loads(os.pread(fd, os.fstat(fd).st_size, 0))
            rows = [dict(zip(('text', 'ids'), ref.render(prompt), strict=True)) for prompt in prompts]
            if diverge:
                rows[-1]['ids'][-1] = rows[-1]['ids'][-2]
            stdout = ''.join(json.dumps(row) + '\n' for row in rows).encode()
            return subprocess.CompletedProcess(argv, 0, stdout, b'')

        with TemporaryDirectory() as directory, patch.object(subprocess, 'run', side_effect=tokenize):
            binary = Path(directory) / 'linked'
            data = b'tokenizer preflight test file, never executed'
            binary.write_bytes(data)
            args = plan, ref, binary, sha256(data).hexdigest(), directory
            inputs.preflight(*args)
            diverge = True
            with self.assertRaisesRegex(ValueError, 'native tokenizer preflight failed'):
                inputs.preflight(*args)


if __name__ == '__main__':
    unittest.main()
