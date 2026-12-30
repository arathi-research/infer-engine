"""Frozen native-canary HTTP cases and checks against private worker receipts."""

import codecs
from copy import deepcopy
import json
import re


_MODEL = 'native-canary'
_CHAT = '/v1/chat/completions'
_VOCAB = 248320
_STOPS = (248044, 248046)
_COMPLETION_ID = re.compile(r'chatcmpl-[0-9a-f]{32}')
_TOOL_ID = re.compile(r'call_[0-9a-f]{24}')
_XML_CALL = re.compile(r'<tool_call>\s*<function=([A-Za-z0-9_.-]+)>\s*'
                       r'<parameter=item>([^<]*)</parameter>\s*</function>\s*</tool_call>')


def _body(prompt, cap=16, **more):
    return dict(model=_MODEL, messages=[dict(role='user', content=prompt)], max_tokens=cap,
                temperature=0, reasoning_effort='off', **more)


def _reply(text):
    return 'Reply with exactly this text and nothing else: ' + text


def _case(case, body, status=200, **expected):
    return dict(case=case, body=body, status=status, **expected)


_GREETING = 'Hello there!'
_UNICODE = 'café 雪 🧪'
_RESET = 'reset ready'
_TOOL_NAME, _ITEM, _COLOR = 'lookup_color', 'lantern', 'violet'
_TOOL_BODY = _body(
    'Use lookup_color to find the color of the lantern. Once the tool answers, reply with only '
    'the color, with no punctuation.', 96,
    tools=[dict(type='function', function=dict(name=_TOOL_NAME, description='Look up the color of an item.',
        parameters=dict(type='object', properties={'item': dict(type='string', enum=[_ITEM])},
                        required=['item'], additionalProperties=False)))], tool_choice='auto')
_FIXTURE_ID = 'call_frozen_color_lookup'
_TOOL_RESULT = dict(_TOOL_BODY, max_tokens=16, messages=[
    *_TOOL_BODY['messages'],
    dict(role='assistant', content=None, tool_calls=[dict(id=_FIXTURE_ID, type='function',
        function=dict(name=_TOOL_NAME, arguments=json.dumps({'item': _ITEM})))]),
    dict(role='tool', tool_call_id=_FIXTURE_ID, content=_COLOR),
])
_CANCEL_PROMPT = ''.join(f'Ledger entry {i:03d}: amber lantern on the shelf.\n' for i in range(230)) + (
    '\nContinue the ledger for the next one hundred entries, one entry per line.')
_USAGE = {'include_usage': True}
_CASES = (
    _case('missing_bearer', _body(_reply(_GREETING)), 401, auth='missing', error='unauthorized'),
    _case('invalid_bearer', _body(_reply(_GREETING)), 401, auth='invalid', error='unauthorized'),
    _case('models', None, path='/v1/models', method='GET'),
    _case('malformed_json', '{"messages":[', 400, raw=True, error='invalid or unsupported request'),
    _case('cap_low', _body(_reply(_GREETING), 0), 400, error='invalid or unsupported request'),
    _case('cap_high', _body(_reply(_GREETING), 8193), 400, error='invalid or unsupported request'),
    _case('greeting', _body(_reply(_GREETING)), finish='stop', answer=_GREETING),
    _case('greeting_stream', _body(_reply(_GREETING), stream=True, stream_options=_USAGE),
          finish='stop', answer=_GREETING, control='greeting'),
    _case('unicode', _body(_reply(_UNICODE), 32, stream=True, stream_options=_USAGE),
          finish='stop', answer=_UNICODE),
    _case('length', _body(_reply(_GREETING), 1), finish='length', control='greeting'),
    _case('cancel', _body(_CANCEL_PROMPT, 256, stream=True), finish='cancelled', cancel=True),
    _case('reset', _body(_reply(_RESET)), finish='stop', answer=_RESET),
    _case('tool_query', _TOOL_BODY, finish='stop'),
    _case('tool_result', _TOOL_RESULT, finish='stop', answer=_COLOR),
)
NROWS = len(_CASES)


def _prompt_ids(body, reference):
    if not body.get('tools'):
        return reference.render(dict(prompt=body['messages'][0]['content'], max_tokens=body['max_tokens']))[1]

    # Render the fixed Qwen tool history directly, independently of native_chat's
    # ingestion. IDs are checked on the HTTP side but are not part of this template.
    template = reference._template
    tokenizer = reference._tokenizer
    if '<function=' not in template.source:
        raise ValueError('unsupported API tool template')
    messages = []
    for message in body['messages']:
        m = dict(role=message['role'], content=message['content'] or '')
        if m['role'] == 'assistant':
            m['tool_calls'] = [dict(function=dict(name=_TOOL_NAME, arguments={'item': _ITEM}))]
        messages.append(m)
    rendered = template.render(messages, tools=[tool['function'] for tool in body['tools']], enable_thinking=False)
    ids = tokenizer.encode(rendered, parse_special=True)
    if reference.decode(ids) != rendered:
        raise ValueError('unsupported API prompt encoding')
    return ids


def requests(reference):
    rows = deepcopy(list(_CASES))
    total_prompt = total_cap = 0
    for row in rows:
        if 'finish' not in row:
            continue
        ids = _prompt_ids(row['body'], reference)
        if not _tokens(ids) or not ids or (row.get('cancel') and not 3000 <= len(ids) <= 4000):
            raise ValueError('unsupported API prompt tokenization')
        row['prompt_ids'] = ids
        cap = row['body']['max_tokens']
        total_prompt += len(ids)
        total_cap += cap
        if row['finish'] == 'length':
            row['answer_ids'] = reference.raw(_GREETING)[:cap]
            row['answer'] = reference.decode(row['answer_ids'])
        elif 'answer' in row:
            row['answer_ids'] = reference.raw(row['answer'])
        if 'answer_ids' in row:
            tokens = row['answer_ids']
            if (not row['answer'] or not _tokens(tokens, cap) or not tokens or
                    any(i in _STOPS for i in tokens) or reference.decode(tokens) != row['answer']):
                raise ValueError('unsupported API answer tokenization')
    if total_prompt >= 6500 or total_cap > 1000:
        raise ValueError('API case token budget exceeded')
    return rows


def exercise(rows, exchange):
    if type(rows) is not list or len(rows) != NROWS:
        raise ValueError('invalid API case rows')
    records = []
    for row in rows:
        body = row['body']
        record = exchange(body.encode('ascii') if row.get('raw') else body,
                          path=row.get('path', _CHAT), auth=row.get('auth', 'valid'),
                          method=row.get('method', 'POST'), cancel=row.get('cancel', False))
        if type(record) is not dict:
            raise ValueError('invalid API exchange record')
        records.append(record)
    return records


class _Mismatch(ValueError):
    pass


def _require(condition, field):
    if not condition:
        raise _Mismatch(field)


def _object(obj, keys):
    return type(obj) is dict and obj.keys() == keys


def _same(actual, expected):
    # Python otherwise equates True, 1, and 1.0 in nested lists and objects.
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(_same(actual[k], v) for k, v in expected.items())
    if type(expected) is list:
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _tokens(ids, cap=6500):
    return type(ids) is list and len(ids) <= cap and all(type(i) is int and 0 <= i < _VOCAB for i in ids)


def _trace(row, trace):
    _require(_object(trace, {'prompt_ids', 'max_tokens', 'ids', 'finish', 'stop_id'}), 'trace')
    prompt, cap, ids, finish, stop = (trace[k] for k in ('prompt_ids', 'max_tokens', 'ids', 'finish', 'stop_id'))
    _require(_tokens(prompt) and prompt == row['prompt_ids'], 'prompt_ids')
    _require(type(cap) is int and cap == row['body']['max_tokens'], 'max_tokens')
    _require(_tokens(ids, cap) and all(i not in _STOPS for i in ids), 'completion_ids')
    _require(type(finish) is str and finish == row['finish'], 'worker_finish')
    if finish == 'stop':
        _require(type(stop) is int and stop in _STOPS and len(ids) < cap, 'stop_id')
    else:
        _require(stop is None, 'stop_id')
        # Cancellation must reach the fence without a token being observed by the
        # client; a late disconnect after decode starts is not prefill evidence.
        _require(len(ids) == (cap if finish == 'length' else 0), 'completion_tokens')
    return dict(prompt_tokens=len(prompt), completion_tokens=len(ids), total_tokens=len(prompt) + len(ids))


def _decoded(chunks, stream):
    try:
        if not stream:
            return b''.join(chunks).decode(), None
        decoder = codecs.getincrementaldecoder('utf-8')('strict')
        fragments = [t for chunk in chunks if (t := decoder.decode(chunk))]
        if tail := decoder.decode(b'', final=True):
            fragments.append(tail)
        return ''.join(fragments), fragments
    except (UnicodeError, KeyError):
        raise _Mismatch('decoded_tokens') from None


def _identity(obj, kind, extra):
    fields = {'id', 'object', 'created', 'model', 'choices'} | extra
    _require(_object(obj, fields), 'response_shape')
    ident, created = obj['id'], obj['created']
    _require(type(ident) is str and _COMPLETION_ID.fullmatch(ident) and type(created) is int and created > 0 and
             obj['model'] == _MODEL and obj['object'] == kind, 'response_identity')
    return ident, created


def _choice(event, value_field, finish):
    choices = event['choices']
    _require(type(choices) is list and len(choices) == 1, 'choices')
    choice = choices[0]
    _require(_object(choice, {'index', value_field, 'finish_reason'}) and
             type(choice['index']) is int and choice['index'] == 0, 'choices')
    _require(_same(choice['finish_reason'], finish), 'finish_reason')
    return choice[value_field]


def _stream(data, usage, finish, fragments):
    # exchange only returns these decoded events after observing the wire [DONE].
    _require(type(data) is list and len(data) == len(fragments) + 3, 'sse_frames')
    kind = 'chat.completion.chunk'
    identity = _identity(data[0], kind, set())
    _require(_choice(data[0], 'delta', None) == {'role': 'assistant'}, 'sse_role')
    for index, content in enumerate(fragments, 1):
        event = data[index]
        _require(_identity(event, kind, set()) == identity, 'response_identity')
        _require(_choice(event, 'delta', None) == {'content': content}, 'sse_content')
    final, report = data[-2:]
    _require(_identity(final, kind, set()) == identity and
             _identity(report, kind, {'usage'}) == identity, 'response_identity')
    _require(_choice(final, 'delta', finish) == {}, 'sse_terminal')
    _require(report['choices'] == [] and _same(report['usage'], usage), 'usage')
    return identity[0]


def _tool_call(message, decoded):
    calls = message['tool_calls']
    _require(type(calls) is list and len(calls) == 1, 'tool_calls')
    call = calls[0]
    _require(_object(call, {'id', 'type', 'function'}) and call['type'] == 'function' and
             type(call['id']) is str and _TOOL_ID.fullmatch(call['id']), 'tool_calls')
    fn = call['function']
    _require(_object(fn, {'name', 'arguments'}) and fn['name'] == _TOOL_NAME and
             type(fn['arguments']) is str, 'tool_name')
    try:
        # A tuple of pairs preserves duplicate keys and cannot be a JSON array.
        args = json.loads(fn['arguments'], object_pairs_hook=tuple)
    except (ValueError, RecursionError):
        raise _Mismatch('tool_arguments') from None
    _require(args == (('item', _ITEM),), 'tool_arguments')
    match = _XML_CALL.search(decoded)
    _require(match and match[1] == fn['name'] and match[2].removeprefix('\n').removesuffix('\n') == _ITEM,
             'decoded_tool_call')
    content = decoded[:match.start()] + decoded[match.end():]
    _require(not content.strip() and _same(message['content'], content or None), 'tool_content')


def _completion(data, usage, finish, decoded, *, tool=False):
    ident, _ = _identity(data, 'chat.completion', {'usage'})
    message = _choice(data, 'message', 'tool_calls' if tool else finish)
    fields = {'role', 'content', 'tool_calls'} if tool else {'role', 'content'}
    _require(_object(message, fields) and message['role'] == 'assistant', 'message')
    _require(_same(data['usage'], usage), 'usage')
    if tool:
        _tool_call(message, decoded)
    else:
        _require(_same(message['content'], decoded), 'decoded_content')
    return ident


def _generated(row, data, trace, usage, chunks, controls):
    ids, finish = trace['ids'], trace['finish']
    stream = row['body'].get('stream', False)
    decoded, fragments = _decoded(chunks, stream)
    ident = (_stream(data, usage, finish, fragments) if stream else
             _completion(data, usage, finish, decoded, tool=row['case'] == 'tool_query'))
    if 'answer' in row:
        _require(decoded == row['answer'], 'answer')
        _require(ids == row['answer_ids'], 'answer_ids')
    if 'control' in row:
        _require(row['control'] in controls, 'missing_control')
        control = controls[row['control']]
        if finish == 'length':
            _require(ids == control['ids'][:trace['max_tokens']], 'control_ids')
        else:
            _require(ids == control['ids'] and trace['stop_id'] == control['stop_id'], 'control_ids')
    return ident


def _record(row, record, reference, controls):
    keys = {'status', 'data', 'trace'}
    cancel = row.get('cancel', False)
    _require(_object(record, keys | {'busy_status'} if cancel else keys), 'record')
    _require(_same(record['status'], row['status']), 'status')
    data, trace = record['data'], record['trace']
    if 'finish' not in row:
        _require(trace is None, 'unexpected_trace')
        expected = ({'error': {'message': row['error']}} if 'error' in row else
                    {'object': 'list', 'data': [{'id': _MODEL, 'object': 'model', 'owned_by': 'local'}]})
        _require(_same(data, expected), 'response_body')
        return None, None
    usage = _trace(row, trace)
    if cancel:
        _require(data is None and _same(record['busy_status'], 429), 'cancel_busy')
        return usage, None
    chunks = map(reference._tokenizer.token_bytes, trace['ids'])
    return usage, _generated(row, data, trace, usage, chunks, controls)


def check(rows, records, reference):
    metrics = dict(matched_requests=0, prompt_tokens=0, completion_tokens=0,
                   streams=0, cancellations=0, tool_calls=0, split_utf8=False, failures=[])

    def result(request=None, field=None):
        difference = None if field is None else dict(request=request, field=field)
        return dict(difference=difference, metrics=metrics)

    if type(rows) is not list or len(rows) != NROWS:
        return result(0, 'requests')
    if type(records) is not list or len(records) != NROWS:
        return result(min(len(records), NROWS) if type(records) is list else 0, 'records')
    expected = requests(reference)
    for i, (row, want) in enumerate(zip(rows, expected)):
        if not _same(row, want):
            return result(i, 'request_identity')

    controls, identities = {}, set()
    for i, (row, record) in enumerate(zip(rows, records)):
        try:
            usage, ident = _record(row, record, reference, controls)
            if row['case'] == 'unicode':
                decoder = codecs.getincrementaldecoder('utf-8')('strict')
                for token in record['trace']['ids']:
                    decoder.decode(reference._tokenizer.token_bytes(token))
                    if decoder.getstate()[0]:
                        metrics['split_utf8'] = True
                        break
                _require(metrics['split_utf8'], 'no_split_utf8')
            if ident is not None:
                _require(ident not in identities, 'response_identity')
                identities.add(ident)
        except _Mismatch as exc:
            metrics['failures'].append(dict(request=i, field=exc.args[0]))
            continue
        if row['case'] == 'greeting':
            controls[row['case']] = record['trace']
        metrics['matched_requests'] += 1
        if usage is not None:
            metrics['prompt_tokens'] += usage['prompt_tokens']
            metrics['completion_tokens'] += usage['completion_tokens']
            metrics['streams'] += int(row['body'].get('stream', False) and not row.get('cancel', False))
            metrics['cancellations'] += int(row.get('cancel', False))
            metrics['tool_calls'] += int(row['case'] == 'tool_query')
    failures = metrics['failures']
    return result(**failures[0]) if failures else result()
