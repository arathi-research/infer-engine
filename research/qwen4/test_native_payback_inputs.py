"""Exercise the fixed payback panel without a model pack or device."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import deep256_project_controls as controls
import deep256_project_costs as costs
import native_coding as coding
import native_inputs as native
import native_payback_inputs as inputs
from test_native_repair_inputs import Fragments as RepairFragments, _FRAME, _plan as _previous

_CASES = tuple((domain, controls.suites()[domain][i].primary.task.name)
               for domain, i in (('library', 0), ('telemetry', 2), ('library', 4)))


def _prompts():
    files = {**controls.files('library'), **controls.files('telemetry')}
    return [dict(coding._cli(costs.body(*case, 'full', files=files)), max_tokens=512) for case in _CASES]


class Fragments(RepairFragments):
    def __init__(self, *, file_tokens=768, crossing=False, sizes=None):
        super().__init__()
        self.project = self.files['library'] + self.files['telemetry']
        self.file_tokens = file_tokens
        self.crosses_joint_footer = crossing
        self.sizes = {} if sizes is None else dict(zip((r['prompt'] for r in _prompts()), sizes, strict=True))

    def render(self, request):
        prompt = request['prompt']
        if not prompt.startswith(self.project):
            return super().render(request)
        prefix = _FRAME + self.project
        rest = prompt[len(self.project):] + '</user><assistant>'
        split, tail = int(self.crosses_joint_footer), 1 - self.file_tokens
        # All three tasks share tokens after the footer. Optionally fold the
        # first byte after the footer into its final token without changing text.
        parts = [prefix[:tail], *prefix[tail:-1], prefix[-1:] + rest[:split], *rest[split:8], rest[8:]]
        if prompt in self.sizes:
            parts[-1:-1] = [''] * (self.sizes[prompt] - len(parts))
        return prefix + rest, [self._id(part) for part in parts]


def _plan(ref):
    return inputs.make_plan(_previous(ref), ref)


class PaybackInputs(unittest.TestCase):
    def test_exact_panel_preserves_repair_scope_and_changes_only_revision(self):
        ref = Fragments()
        previous = _previous(ref)
        plan = inputs.make_plan(previous, ref)
        self.assertEqual(inputs.CASES, _CASES)
        self.assertEqual(inputs.STARTS, (0, 4, 8))
        self.assertEqual(inputs.NROWS, 13)
        prompts = _prompts()
        a, b = (plan['requests'][mode] for mode in ('A', 'B'))
        self.assertEqual([row['op'] for row in a], (['split'] * 3 + ['reset']) * 2 + ['split'] * 5)
        self.assertEqual([row['op'] for row in b],
                         ['save', 'reuse', 'reuse', 'reset'] * 2 + ['save'] + ['reuse'] * 4)
        self.assertEqual([dict(left, op=right['op']) for left, right in zip(a, b, strict=True)], b)
        self.assertEqual(len({row['branch'] for row in a[:3]}), 3)
        self.assertEqual(len({tuple(row[key] for key in ('owner', 'workspace', 'share', 'generation', 'revision'))
                              for row in a[:3]}), 1)
        for start, cut in zip(inputs.STARTS, (8, 384, 768), strict=True):
            with self.subTest(start=start):
                rows = a[start:start + 3]
                self.assertEqual(rows, [dict(row, cut=cut) for row in a[:3]])
                self.assertEqual([{key: row[key] for key in ('prompt', 'max_tokens')} for row in rows], prompts)
                self.assertTrue(all(row['prompt'].startswith(ref.project + '\n') for row in rows))
        for mode, rows in (('A', a), ('B', b)):
            self.assertEqual(rows[3], previous['requests'][mode][6])
            self.assertEqual(rows[7], rows[3])
            self.assertNotEqual(rows[10]['revision'], rows[11]['revision'])
            self.assertEqual(rows[11], dict(rows[10], revision=rows[11]['revision']))
            self.assertEqual(rows[12], rows[10])
        self.assertEqual(sum(row['max_tokens'] for row in a), 5680)
        self.assertEqual(tuple(plan['specs']), native.ORDER)
        task_specs = [dict(prompt_ids=ref.render(row)[1], max_tokens=512) for row in prompts]
        for arm in native.ORDER:
            reset = previous['specs'][arm]['requests'][6]
            rows = plan['specs'][arm]['requests']
            self.assertEqual(rows, (task_specs + [reset]) * 2 + task_specs + task_specs[-1:] * 2)
            self.assertTrue(all(plan['marker'] not in ref.decode(row['prompt_ids']).lower() for row in rows))

    def test_common_cuts_and_maximal_boundary_from_full_renders(self):
        for crossing, maximal in ((False, 768), (True, 760)):
            with self.subTest(crossing=crossing):
                ref = Fragments(crossing=crossing)
                plan = _plan(ref)
                requests = plan['requests']['A']
                specs = plan['specs']['A1']['requests']
                limit = _FRAME + ref.project
                for start, cut in zip(inputs.STARTS, (8, 384, maximal), strict=True):
                    variants = [row['prompt_ids'] for row in specs[start:start + 3]]
                    self.assertEqual({row['cut'] for row in requests[start:start + 3]}, {cut})
                    self.assertEqual(len({tuple(ids[:cut]) for ids in variants}), 1)
                    suffixes = {tuple(ids[cut:]) for ids in variants}
                    self.assertEqual(len(suffixes), 3)
                    self.assertNotIn((), suffixes)
                    self.assertTrue(limit.startswith(ref.decode(variants[0][:cut])))
                largest = specs[8]['prompt_ids']
                self.assertEqual(len({tuple(row['prompt_ids'][:maximal + 8]) for row in specs[8:11]}), 1)
                self.assertFalse(limit.startswith(ref.decode(largest[:maximal + 8])))
                self.assertEqual(ref.decode(largest[:maximal]) == limit, not crossing)

    def test_rebuild_rejects_nonmaximal_equal_cuts_and_post_render_drift(self):
        ref = Fragments()
        saved = json.dumps(_plan(ref))
        inputs.check_plan(json.loads(saved), ref)
        with patch.object(ref, 'crosses_joint_footer', True), self.assertRaisesRegex(ValueError, 'payback plan drift'):
            inputs.check_plan(json.loads(saved), ref)
        changed = json.loads(saved)
        for rows in changed['requests'].values():
            for row in rows[8:]:
                row['cut'] = 760
        with self.assertRaisesRegex(ValueError, 'payback plan drift'):
            inputs.check_plan(changed, ref)

    def test_rebuild_rejects_changed_repeat_scope_and_revision(self):
        ref = Fragments()
        plan = _plan(ref)
        saved = json.dumps(plan)
        first = plan['requests']['A'][0]
        for ordinal, key, value in ((4, 'branch', plan['requests']['A'][1]['branch']),
                                    (8, 'generation', 2), (11, 'revision', first['revision']),
                                    (12, 'revision', plan['requests']['A'][11]['revision'])):
            with self.subTest(ordinal=ordinal, field=key):
                changed = json.loads(saved)
                for rows in changed['requests'].values():
                    rows[ordinal][key] = value
                with self.assertRaisesRegex(ValueError, 'payback plan drift'):
                    inputs.check_plan(changed, ref)

    def test_requires_an_unchanged_predecessor(self):
        ref = Fragments()
        previous = json.loads(json.dumps(_previous(ref)))
        previous['specs']['B2']['requests'][-1]['prompt_ids'][0] = True
        with self.assertRaisesRegex(ValueError, 'repair plan drift'):
            inputs.make_plan(previous, ref)

    def test_largest_cut_must_strictly_exceed_previous_maximum(self):
        with self.assertRaisesRegex(ValueError, 'maximal cut must exceed'):
            _plan(Fragments(file_tokens=744))
        self.assertEqual(_plan(Fragments(file_tokens=752))['requests']['A'][8]['cut'], 752)

    def test_prompt_id_ceiling_counts_all_worker_rows_including_controls(self):
        plan = _plan(Fragments(sizes=(1634, 1635, 1635)))
        self.assertEqual(sum(len(row['prompt_ids']) for row in plan['specs']['A1']['requests']), 18_000)
        with self.assertRaisesRegex(ValueError, 'worker prompt ID ceiling exceeded'):
            _plan(Fragments(sizes=(1636, 1635, 1634)))

    def test_linked_preflight_checks_even_the_last_revision_return(self):
        fragments = Fragments()
        plan = _plan(fragments)
        ref = coding.Reference.__new__(coding.Reference)
        ref.render, ref.decode = fragments.render, fragments.decode
        diverge = False

        def tokenize(argv, *, pass_fds, **_):
            fd = pass_fds[1]
            prompts = json.loads(os.pread(fd, os.fstat(fd).st_size, 0))
            self.assertEqual(len(prompts), 13)
            rows = [dict(zip(('text', 'ids'), ref.render(prompt), strict=True)) for prompt in prompts]
            if diverge:
                with patch.object(fragments, 'crosses_joint_footer', True):
                    text, ids = ref.render(prompts[-1])
                self.assertEqual(text, rows[-1]['text'])
                rows[-1]['ids'] = ids
            stdout = ''.join(json.dumps(row) + '\n' for row in rows).encode()
            return subprocess.CompletedProcess(argv, 0, stdout, b'')

        with TemporaryDirectory() as directory, patch.object(subprocess, 'run', side_effect=tokenize):
            binary = Path(directory) / 'linked'
            data = b'linked tokenizer preflight fixture, never executed'
            binary.write_bytes(data)
            args = plan, ref, binary, sha256(data).hexdigest(), directory
            inputs.preflight(*args)
            diverge = True
            with self.assertRaisesRegex(ValueError, 'native tokenizer preflight failed'):
                inputs.preflight(*args)


if __name__ == '__main__':
    unittest.main()
