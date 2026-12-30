"""Synthetic boundary records only; no tokenizer assets or replacement execution."""
import json
import unittest

import deep256_campaign as campaign
import deep256_panel as panel
import deep256_project_controls as controls
import deep256_project_costs as costs
import native_boundary as boundary
import native_coding as coding


# Visible IDs are specified, never derived from an expected answer.
# The route fixture is the portable v1 pattern.
_PROMPT = [7, 248044]
_CAP = campaign.CAP
_ROUTES = '00000101000201030004010500060107' * 40


def _capture(*cases, context=len(_PROMPT) + _CAP, decode=lambda ids: bytes(ids).decode()):
    spec = dict(source='a' * 40, binary='b' * 64, model='c' * 64, policy='d' * 64,
                context=context, residency=[[1, 3, 5, 7] for _ in range(40)],
                requests=[dict(prompt_ids=p, max_tokens=cap) for p, cap, _ in cases])
    events = [dict(event='open', version=1, binding=boundary.binding_id(spec))]
    rows = []
    for generation, (prompt, cap, ids) in enumerate(cases, 1):
        n = len(prompt)
        events.append(dict(event='begin', generation=generation, context=context,
                           max_tokens=cap, prompt_tokens=n))
        limited = len(ids) == cap
        picks = ids if limited else [*ids, 248046]
        for position in range(0, n, 8):
            inputs = prompt[position:position + 8]
            width = len(inputs)
            pick = picks[0] if position + width == n else 0
            events.append(dict(event='window', generation=generation, phase='prompt', position=position,
                               width=width, inputs=inputs, picks=[0] * (width - 1) + [pick],
                               commit=width, routes=_ROUTES * width))
        for i, pick in enumerate(picks[1:]):
            events.append(dict(event='window', generation=generation, phase='decode', position=n + i,
                               width=1, inputs=[ids[i]], picks=[pick], commit=1, routes=_ROUTES))
        terminal = dict(finish_reason='length' if limited else 'stop', stop_id=None if limited else 248046)
        events.append(dict(event='fence', generation=generation, committed=n + len(picks) - 1,
                           pending=ids[-1] if limited else None, **terminal))
        rows.append(dict(text=decode(ids), ids=ids, prompt_tokens=n, completion_tokens=len(ids), **terminal))
    events.append(dict(event='close', requests=len(rows)))
    trace = b''.join((json.dumps(dict(event, ns=i)) + '\n').encode() for i, event in enumerate(events, 1))
    return spec, trace, rows


def _bind(capture, *, row=None, index=0, batch=False):
    spec, trace, rows = capture
    evidence, _ = coding._evidence(coding.prepare(*coding.CASE), rows[index] if row is None else row,
                                   spec=spec, trace=trace, rows=rows if batch else None, index=index,
                                   rendered='synthetic span', prompt_ids=_PROMPT, decode=lambda ids: bytes(ids).decode())
    return evidence


class ProjectInput(unittest.TestCase):
    def test_public_inventory_in_order_then_unmodified_task_for_both_suites(self):
        self.assertEqual(controls.required(*coding.CASE), ('loan_terms.py', 'renewal_horizons.py'))
        for domain, records in controls.suites().items():
            inventory = controls.files(domain)
            for record in records:
                task = record.primary.task
                request = coding.prepare(domain, task.name)
                self.assertEqual(set(request), {'prompt', 'max_tokens'})
                self.assertEqual(request['max_tokens'], _CAP)
                prompt = request['prompt']
                for name, text in inventory.items():
                    block = f'--- BEGIN PROJECT FILE: {name} ---\n{text.rstrip()}\n--- END PROJECT FILE: {name} ---\n'
                    self.assertTrue(prompt.startswith(block))
                    prompt = prompt[len(block):]
                self.assertTrue(prompt.endswith(task.prompt))
                self.assertNotIn(record.primary.gold.rstrip(), prompt)
                self.assertNotIn(record.near_miss.rstrip(), prompt)

    def test_no_role_effort_tools_history_or_cap_override(self):
        body = costs.body(*coding.CASE, 'full')
        user, = body['messages']
        for fields in (dict(messages=[dict(user, role='assistant')]), dict(messages=[user, user]),
                       dict(messages=[dict(user, name='feedback')]), dict(reasoning_effort='off'),
                       dict(chat_template_kwargs={'enable_thinking': True}), dict(tools=[]),
                       dict(max_tokens=_CAP + 1), dict(cache_prompt=True)):
            with self.assertRaises(panel.Invalid):
                coding._cli(dict(body, **fields))
        with self.assertRaises(panel.Invalid):
            coding.prepare('telemetry', coding.CASE[1])


class RepairEvidence(unittest.TestCase):
    def test_decode_visible_bytes_together_without_unicode_normalization(self):
        capture = _capture((_PROMPT, _CAP, [101, 204, 129, 0, 60, 124, 62]))
        row, = capture[2]
        self.assertEqual(_bind(capture)['row_sha256'], boundary.digest(row))
        with self.assertRaisesRegex(panel.Invalid, 'decoding'):
            _bind(capture, row=dict(row, text='é\0<|>'))

    def test_reject_same_count_different_prompt_and_shortened_allowance(self):
        for capture in (_capture(([8, 248044], _CAP, [65])), _capture((_PROMPT, _CAP - 1, [65])),
                        _capture((_PROMPT, _CAP, [65]), context=len(_PROMPT) + _CAP - 1)):
            with self.assertRaisesRegex(panel.Invalid, 'budget'):
                _bind(capture)

    def test_exact_budget_length_tie_and_one_excess_pick(self):
        exact = _capture((_PROMPT, _CAP, [65] * _CAP))
        self.assertEqual(_bind(exact)['completion_tokens'], _CAP)
        with self.assertRaises(ValueError):
            _bind(_capture((_PROMPT, _CAP, [65] * (_CAP + 1))))

    def test_batch_index_joins_actual_row_not_another_valid_completion(self):
        batch = _capture(([1, 2], 1, [65]), (_PROMPT, _CAP, [66]), ([1, 2], 1, [65]))
        first, repair, _ = batch[2]
        receipt = _bind(batch, index=1, batch=True)
        self.assertEqual(receipt['row_sha256'], boundary.digest(repair))
        for row, index in ((first, 1), (repair, 0), (repair, True), (repair, -2)):
            with self.assertRaises(panel.Invalid):
                _bind(batch, row=row, index=index, batch=True)
        batch[2][0] = dict(first, ids=[67], text='C')
        with self.assertRaises(ValueError):
            _bind(batch, index=1, batch=True)

    def test_numerically_equal_non_integer_rows_fail_detached_and_in_place(self):
        capture = _capture((_PROMPT, _CAP, [1]))
        spec, trace, (row,) = capture
        for fields in (dict(ids=[True]), dict(ids=[1.0]), dict(completion_tokens=True),
                       dict(prompt_tokens=2.0), dict(stop_id=248046.0)):
            altered = dict(row, **fields)
            with self.assertRaises(panel.Invalid):
                _bind(capture, row=altered, batch=True)
            with self.assertRaises(ValueError):
                _bind((spec, trace, [altered]), batch=True)

    def test_swapping_consistent_text_and_ids_cannot_override_captured_picks(self):
        capture = _capture((_PROMPT, _CAP, [65]))
        other = _capture((_PROMPT, _CAP, [66]))
        with self.assertRaises(ValueError):
            _bind(capture, row=other[2][0])
        self.assertNotEqual(_bind(capture)['trace_sha256'], _bind(other)['trace_sha256'])


if __name__ == '__main__':
    unittest.main()
