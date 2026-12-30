import copy
import unittest
from itertools import count

import native_canary_cases as api


_ids = count()


def envelope(kind, choices, **more):
    return dict(id=f'chatcmpl-{next(_ids):032x}', model='native-canary', object=kind,
                created=1462741200, choices=choices, **more)


def response(message, usage, finish='stop'):
    return envelope('chat.completion', [dict(index=0, message=message, finish_reason=finish)], usage=usage)


class ApiCasesTest(unittest.TestCase):
    def test_truncated_replay_is_not_success(self):
        rows = [dict() for _ in range(api.NROWS)]
        self.assertEqual(api.check(rows, [{}], None)['difference'], dict(request=1, field='records'))

    def test_prefill_cancellation_requires_busy_admission_and_fence(self):
        prompt = list(range(3157))
        row = dict(body=dict(max_tokens=256), status=200, prompt_ids=prompt, finish='cancelled', cancel=True)
        trace = dict(prompt_ids=prompt, max_tokens=256, ids=[], finish='cancelled', stop_id=None)
        record = dict(status=200, busy_status=429, data=None, trace=trace)
        usage, ident = api._record(row, record, None, {})
        self.assertEqual(usage, dict(prompt_tokens=3157, completion_tokens=0, total_tokens=3157))
        self.assertIsNone(ident)
        for changed, field in (
            (dict(record, busy_status=200), 'cancel_busy'),
            (dict(record, trace=None), 'trace'),
            (dict(record, trace=dict(trace, ids=[31])), 'completion_tokens'),
            (dict(record, trace=dict(trace, finish='stop', stop_id=248046)), 'worker_finish'),
            (dict(record, trace=dict(trace, prompt_ids=[False, *prompt[1:]])), 'prompt_ids'),
            (dict(record, trace=dict(trace, max_tokens=255)), 'max_tokens'),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(api._Mismatch, field):
                api._record(row, changed, None, {})

    def test_length_replay_cross_checks_worker_prefix_and_usage(self):
        row = dict(case='length', body=dict(max_tokens=1), prompt_ids=[3, 5], finish='length',
                   answer='Hello', answer_ids=[29], control='greeting')
        trace = dict(prompt_ids=[3, 5], max_tokens=1, ids=[29], finish='length', stop_id=None)
        usage = api._trace(row, trace)
        data = response(dict(role='assistant', content='Hello'), usage, 'length')
        controls = {'greeting': {'ids': [29, 34, 55]}}
        self.assertEqual(api._generated(row, data, trace, usage, [b'Hello'], controls), data['id'])
        with self.assertRaisesRegex(api._Mismatch, 'control_ids'):
            api._generated(row, data, trace, usage, [b'Hello'], {'greeting': {'ids': [34, 29]}})
        with self.assertRaisesRegex(api._Mismatch, 'missing_control'):
            api._generated(row, data, trace, usage, [b'Hello'], {})
        with self.assertRaisesRegex(api._Mismatch, 'usage'):
            api._generated(row, dict(data, usage=dict(usage, completion_tokens=True)),
                           trace, usage, [b'Hello'], controls)
        for changes, field in ((dict(ids=[]), 'completion_tokens'), (dict(stop_id=248046), 'stop_id')):
            with self.subTest(field=field), self.assertRaisesRegex(api._Mismatch, field):
                api._trace(row, dict(trace, **changes))

    def test_stream_validates_utf8_fragments_frame_identity_and_terminal(self):
        chunks = [b'caf\xc3', b'\xa9 \xf0\x9f', b'\xa7\xaa']
        trace = dict(ids=[5, 6, 7], finish='stop')
        row = dict(case='unicode', body=dict(stream=True), answer='café 🧪', answer_ids=trace['ids'])
        usage = dict(prompt_tokens=38, completion_tokens=3, total_tokens=41)
        start = envelope('chat.completion.chunk', [])

        def event(delta, finish=None):
            return dict(start, choices=[dict(index=0, delta=delta, finish_reason=finish)])

        records = [event(dict(role='assistant')), event(dict(content='caf')), event(dict(content='é ')),
                   event(dict(content='🧪')), event({}, 'stop'), dict(start, usage=usage)]
        self.assertEqual(api._generated(row, records, trace, usage, chunks, {}), start['id'])
        for index, value, field in (
            (2, event(dict(content='� ')), 'sse_content'),
            (4, event(dict(content=''), 'stop'), 'sse_terminal'),
            (4, event({}, 'length'), 'finish_reason'),
            (5, dict(records[5], id='chatcmpl-' + 'f'*32), 'response_identity'),
            (5, dict(start, usage=dict(usage, total_tokens=40)), 'usage'),
        ):
            changed = copy.copy(records)
            changed[index] = value
            with self.subTest(field=field), self.assertRaisesRegex(api._Mismatch, field):
                api._generated(row, changed, trace, usage, chunks, {})
        with self.assertRaisesRegex(api._Mismatch, 'sse_frames'):
            api._generated(row, records[:-1], trace, usage, chunks, {})
        with self.assertRaisesRegex(api._Mismatch, 'decoded_tokens'):
            api._generated(row, records, trace, usage, chunks[:-1], {})

    def test_well_formed_but_incorrect_answer_is_a_difference(self):
        row = dict(case='reset', body={}, answer='ready', answer_ids=[31])
        trace = dict(ids=[30], finish='stop')
        usage = dict(prompt_tokens=19, completion_tokens=1, total_tokens=20)
        data = response(dict(role='assistant', content='wrong'), usage)
        with self.assertRaisesRegex(api._Mismatch, '^answer$'):
            api._generated(row, data, trace, usage, [b'wrong'], {})
        data['choices'][0]['message']['content'] = 'ready'
        with self.assertRaisesRegex(api._Mismatch, '^answer_ids$'):
            api._generated(row, data, trace, usage, [b'ready'], {})

    def test_tool_call_needs_strict_wire_arguments_and_complete_model_envelope(self):
        raw = '<tool_call>\n<function=lookup_color>\n<parameter=item>\nlantern\n</parameter>\n</function>\n</tool_call>'
        call = dict(type='function', function=dict(name='lookup_color', arguments='{ "item" : "lantern" }'))
        usage = dict(prompt_tokens=203, completion_tokens=24, total_tokens=227)
        message = dict(role='assistant', content=None, tool_calls=[dict(call, id='call_' + 'a'*24)])
        data = response(message, usage, 'tool_calls')
        self.assertEqual(api._completion(data, usage, 'stop', raw, tool=True), data['id'])
        with self.assertRaisesRegex(api._Mismatch, 'decoded_tool_call'):
            api._completion(data, usage, 'stop', raw.removesuffix('</tool_call>'), tool=True)
        for args in ('{"item":"lantern","item":"lantern"}', '{"item":false}', '[["item","lantern"]]'):
            changed = copy.deepcopy(data)
            changed['choices'][0]['message']['tool_calls'][0]['function']['arguments'] = args
            with self.subTest(arguments=args), self.assertRaisesRegex(api._Mismatch, 'tool_arguments'):
                api._completion(changed, usage, 'stop', raw, tool=True)


if __name__ == '__main__':
    unittest.main()
