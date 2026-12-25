"""Read-only historical context evidence and one-request near-boundary oracle.

No endpoint, picker, credentials, admission, grant or output-file operations.
A passing response is not a passing live probe until the caller also reconciles
its single dispatched generation and final ownership.
"""
from functools import lru_cache
import hashlib
import io
import math
import os
from pathlib import Path
import re

import coding_cpu_episode as episode

ev = episode.ev
ROOT = Path(os.environ['INFER_DATA_DIR']) / 'inference-skill-20261117'
IQ_ARCHIVE = Path(os.environ['INFER_IQ_CONTEXT_ARCHIVE']) if os.environ.get('INFER_IQ_CONTEXT_ARCHIVE') else None
SC_ACCEPTANCE = Path(os.environ['INFER_SC_CONTEXT_ARCHIVE']) if os.environ.get('INFER_SC_CONTEXT_ARCHIVE') else None
GENERATOR = episode.FROZEN / 'context128.py'
IQ_MODEL = episode.PRIMARY['strata-iq3']
SC_MODEL = episode.PRIMARY['sglang-quality']
SEEDS = (17, 29, 43)
B_COUNTS = {17: 130003, 29: 130013, 43: 130012}
WINDOW, TARGET, BUDGET = 131072, 129024, 1024
# Independent read-only seals, taken before the comparison. The native archive
# has no parent manifest binding the generator/transcript bytes to its rows.
IQ_SEAL = '59c77f36c8ba707972ece837ee4d385fbcb515d3a9472a1fa28e5389f25fedec'
SC_RECEIPTS = {
    'production_S128_A.json': '07419fa120f8e4b708cd7c0a9877ca57cc9adec68b9a404df926a62a83cee894',
    'startup_flags.json': '79ba7fcd68839810a1e516489dc56e96b016ece5171e831aa2074284d31e5101',
    'identity_context.json': '15f4268e2a1e970fd82e5df6f777e19b3482c5f94ad04e18eee1af89a5c4ba5c',
}


class EvidenceError(ValueError):
    """Static, reportable diagnostic (never includes a private value)."""


def _need(ok, reason):
    if not ok:
        raise EvidenceError(reason)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def _generator():
    return ev.load_module('coding_cpu_context128_fixture', GENERATOR)


def _digest(value):
    return _generator()._digest(value)


def _expected(seed, variant):
    return _generator().expected_records(seed, (0, 3, 7) if variant == 'B' else range(8))


class _Archive:
    def __init__(self, root):
        self.root = root
        self.files = {}

    def load(self, path, *, lines=False, pin=None):
        path = self.root / path
        # Artifact paths must stay within the immutable archive, even if a
        # path was taken from a receipt. Do not follow links into a live tree.
        _need(path.resolve() == path and path.is_relative_to(self.root), 'archive path mismatch')
        data = path.read_bytes()
        digest = _sha(data)
        _need(pin is None or digest == pin, 'archive digest mismatch: ' + path.name)
        self.files[str(path.relative_to(self.root))] = digest
        return [ev.strict_json(line) for line in data.splitlines()] if lines else ev.strict_json(data)


def _panel(exchanges):
    """Join count and generation requests to their real, log-verified responses."""
    counts, calls = {}, []
    for req, res in exchanges:
        route = req['route']
        _need(req['method'] == 'POST' and req['streaming'] is False and route == res['route']
              and route in ('/messages/count_tokens', '/messages'), 'archive request/response route mismatch')
        log = res['logs']
        _need(log['verified'] is True and log['invalidated'] is False and log['errors'] == [],
              'archive server log not verified')
        body = ev.strict_json(res['body'])
        key = _digest(req['payload'])
        if route == '/messages/count_tokens':
            count = body['input_tokens']
            _need(res['status'] == 200 and type(count) is int and count > 0
                  and counts.setdefault(key, count) == count, 'missing/conflicting count response')
        else:
            _need(key in counts, 'generation without prior identical counted request')
            calls.append((key, counts[key], res['status'], body))
    return calls


def _native_generator(g, model, seed, variant, called_hash, count, previous=None):
    r, meta = g['request'], g['generator']
    _need(meta['seed'] == seed and meta['variant'] == variant and meta['request_sha256'] == _digest(r) == called_hash
          and g['count'] == count and meta['target_tokens'] == _generator().TARGETS[variant],
          'generator not bound to the counted request, seed and variant')
    _need(set(r) == {'model', 'system', 'messages', 'thinking', 'temperature', 'max_tokens', 'stream'}
          and r['system'] == _generator().SYSTEM and r['model'] == model and r['stream'] is False
          and r['temperature'] == 0 and r['thinking'] == {'type': 'disabled'}
          and r['max_tokens'] == _generator().BUDGETS[variant] and g['expected'] == _expected(seed, variant),
          'generator contract, model or independent oracle mismatch')
    messages = r['messages']
    _need(isinstance(messages, list) and all(isinstance(m, dict) and set(m) == {'role', 'content'}
          and isinstance(m['content'], str) and m['content'] for m in messages), 'invalid native messages')
    if variant == 'B':
        a_request, a_answer = previous
        _need(meta['previous_request_sha256'] == _digest(a_request)
              and meta['previous_answer_sha256'] == _sha(a_answer.encode())
              and a_request['system'] == r['system'] and len(messages) == 3 and messages[2]['role'] == 'user'
              and messages[:2] == [*a_request['messages'], {'role': 'assistant', 'content': a_answer}],
              'B not a continuation of the actual A request and answer')
    else:
        _need(meta['previous_request_sha256'] is None and meta['previous_answer_sha256'] is None
              and len(messages) == 1 and messages[0]['role'] == 'user', 'unexpected native history')
    return {'seed': seed, 'variant': variant, 'request_sha256': called_hash, 'count_tokens': count,
            'previous_request_sha256': meta['previous_request_sha256'],
            'previous_answer_sha256': meta['previous_answer_sha256']}


def _answer(g, model, seed, variant, call, summary, previous=None):
    key, count, status, body = call
    record = _native_generator(g, model, seed, variant, key, count, previous)
    _need(status == 200 and body['model'] == model and body['role'] == 'assistant' and body['type'] == 'message'
          and body['stop_reason'] == 'end_turn' and body['content'] and all(b['type'] == 'text' for b in body['content']),
          'archive response not a normal answer by the named model')
    answer = ''.join(b['text'] for b in body['content'])
    expected = _expected(seed, variant)
    _need(summary['answer'] == answer and ev.strict_json(answer) == expected,
          'archive answer or source citation mismatch')
    usage = body['usage']
    _need(summary['count'] == count and summary['usage'] == usage and _generator().usage_matches(count, usage)
          and type(usage['output_tokens']) is int and 0 < usage['output_tokens'] <= g['request']['max_tokens']
          and count == (129025 if variant == 'A' else B_COUNTS[seed]), 'archive usage/count mismatch')
    cached = usage.get('cache_read_input_tokens')
    if model == IQ_MODEL:
        _need(type(cached) is int and (cached == 0 if variant == 'A' else cached > 0),
              'missing native A/B cache observation')
    record.update(input_tokens=usage['input_tokens'], cache_read_input_tokens=cached,
                  output_tokens=usage['output_tokens'], expected_records=expected,
                  answer_sha256=_sha(answer.encode()), response_sha256=_digest(body))
    return record, answer


def _overflow(g, model, call, reported_body):
    key, count, status, body = call
    record = _native_generator(g, model, 17, 'C', key, count)
    _need(status == 400 and body == reported_body and not body.get('content') and not body.get('usage')
          and count > WINDOW, 'no bound pre-generation overflow rejection')
    message = body['error']['message']
    if model == IQ_MODEL:
        m = re.search(r'prompt \((\d+) tokens\) \+ max tokens \((\d+)\) exceeds the context \((\d+)\)', message)
        _need(m and tuple(map(int, m.groups())) == (count, g['request']['max_tokens'], WINDOW), 'wrong native overflow')
        rejected = count
    else:
        m = re.search(r'input \((\d+) tokens\) is longer than the model.s context length \((\d+) tokens\)', message)
        _need(m and int(m[1]) > WINDOW and int(m[2]) == WINDOW, 'wrong SC4 overflow')
        rejected = int(m[1])
    return dict(record, status=status, rejected_input_tokens=rejected, window_tokens=WINDOW,
                error_type=body['error']['type'], response_sha256=_digest(body))


def _payload(native):
    # Match the existing _primary request, including insertion order for the
    # exact ev.encode wire-body receipt. No recalibration or count endpoint.
    return {'model': 'strata-iq3', 'messages': [{'role': 'system', 'content': native['system']},
                                                 *native['messages']], 'temperature': 0, 'seed': 17,
            'max_tokens': BUDGET, 'stream': True, 'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'enable_thinking': False}}


def _iq3_history():
    _need(IQ_ARCHIVE is not None and IQ_ARCHIVE.is_absolute() and IQ_ARCHIVE.is_dir(),
          'INFER_IQ_CONTEXT_ARCHIVE must name an existing absolute archive directory')
    a = _Archive(IQ_ARCHIVE)
    config = a.load('strata/config.json')
    args = config['args']
    _need(config['model_name'] == IQ_MODEL and config['parallel'] == 1 and config['port'] == 18080
          and args[args.index('--max-context') + 1] == str(WINDOW), 'not the private one-slot native recipe')
    rows = a.load('context/rows.jsonl', lines=True)
    ids = {(r['task_id'], r['seed']): r for r in rows}
    _need(len(rows) == len(ids) == 4 and set(ids) == {('S128-AB', s) for s in SEEDS} | {('S128-C', 17)}
          and len({r['episode_id'] for r in rows}) == 4, 'missing or duplicate native archive row')
    report = {'model': IQ_MODEL, 'scope': 'historical one-slot private native recipe; not this picker invocation',
              'window_tokens': WINDOW, 'parallel': 1, 'port': config['port'], 'kv': args[args.index('--kv') + 1],
              'config_sha256': a.files['strata/config.json'], 'archive_root': str(IQ_ARCHIVE), 'rows': []}
    for (task, seed), row in ids.items():
        eid = row['episode_id']
        _need(re.fullmatch('[a-f0-9]{32}', eid) and row['passed'] is True and row['suite'] == 'context128'
              and row['failure_kind'] is None and row['hard_safety_failure'] is False and row['judge']['passed'] is True
              and row['judge']['failures'] == [] and row['model'] == IQ_MODEL and row['profile_id'] == 'strata:' + IQ_ARCHIVE.name
              and row['config_sha256'] == report['config_sha256'], 'invalid native archive row/recipe')
        d = Path('context/rows.jsonl.artifacts') / eid
        for kind, filename in [('request', 'requests.json'), ('transcript', 'transcript.json')]:
            _need(row[kind + '_artifact'] == str(IQ_ARCHIVE / d / filename), 'foreign episode artifact')
        transcript, requests = a.load(d/'transcript.json'), a.load(d/'requests.json')
        calls = _panel(zip(requests, transcript['responses'], strict=True))
        if task == 'S128-C':
            _need(len(calls) == 1 and row['finish_reason'] == 'context_overflow', 'invalid overflow episode')
            report['overflow'] = dict(_overflow(a.load(d/'C-generator.json'), IQ_MODEL, calls[0],
                                                row['judge']['overflow']), episode_id=eid)
            continue
        summaries = row['context_results']
        _need(len(calls) == 2 and set(summaries) == {'S128-A', 'S128-B'} and row['finish_reason'] == 'end_turn'
              and transcript['evidence']['context_results'] == summaries, 'invalid archive AB episode')
        previous = None
        for variant, call in zip('AB', calls, strict=True):
            path = d / (variant + '-generator.json')
            g = a.load(path)
            s = summaries['S128-' + variant]
            _need(s['passed'] is True and s['usage'] == row['usage'][variant], 'unbound row usage/pass')
            record, answer = _answer(g, IQ_MODEL, seed, variant, call, s, previous)
            report['rows'].append(dict(record, episode_id=eid, generator_path=str(path),
                                       generator_sha256=a.files[str(path)]))
            previous = (g['request'], answer)
            if seed == 17 and variant == 'A':
                report['openai_request_sha256'] = _sha(ev.encode(_payload(g['request'])))
    _need(_digest(a.files) == IQ_SEAL, 'native archive artifact seal mismatch')
    return dict(report, archive_seal_sha256=IQ_SEAL, files_sha256=a.files, status='historical_verified')


def _sc_exchanges(a, row):
    first, last = row['request_first'], row['request_last']
    _need(type(first) is type(last) is int and 0 < first <= last <= 159, 'invalid SC4 request span')
    for i in range(first, last + 1):
        path = Path('context') / f'request-{i:05}'
        responses = a.load(path/'response.json')
        _need(isinstance(responses, list) and len(responses) == 1, 'ambiguous SC4 response')
        yield a.load(path/'request.json'), responses[0]


def _sc4_history():
    _need(SC_ACCEPTANCE is not None and SC_ACCEPTANCE.is_absolute() and SC_ACCEPTANCE.is_dir(),
          'INFER_SC_CONTEXT_ARCHIVE must name an existing absolute acceptance directory')
    a = _Archive(SC_ACCEPTANCE)
    gate, launch, identity = (a.load(k, pin=pin) for k, pin in SC_RECEIPTS.items())
    _need(all(r['passed'] is True and r['campaign_id'] == gate['campaign_id'] for r in (gate, launch, identity)),
          'SC4 archive acceptance campaign mismatch')
    ref = gate['evidence']
    _need(ref['path'] == str(SC_ACCEPTANCE / 'context/results.json'), 'SC4 acceptance points outside results')
    results = a.load('context/results.json', pin=ref['sha256'])
    _need(results['state'] == 'complete' and results['protocol_passed'] is True and results['context_requested'] is True
          and results['logical_context'] == WINDOW and results['seeds'] == list(SEEDS) and results['model'] == SC_MODEL
          and _sha(GENERATOR.read_bytes()) in [digest for path, digest in results['source_sha256'].items()
                                               if Path(path).name == 'context128.py'], 'invalid SC4 result or generator provenance')
    rows = {row['id']: row for row in results['rows']}
    _need(len(rows) == len(results['rows']) == len(gate['context_rows']) and set(rows) == set(gate['context_rows'])
          and all(r['passed'] is True and r['state'] == 'complete' for r in rows.values()), 'invalid SC4 accepted rows')
    effective = launch['effective']
    card = rows['identity']['evidence']['model_card']
    _need(card['id'] == effective['served_model_name'] == SC_MODEL and card['max_model_len'] == effective['context_length'] == WINDOW
          and identity['direct']['passed'] is True and identity['direct']['model_id'] == SC_MODEL
          and identity['direct']['context'] == WINDOW and identity['direct']['physical_pool_cap'] == effective['max_total_tokens']
          and identity['direct']['max_running_requests'] == effective['max_running_requests'] == 1, 'SC4 recipe/identity mismatch')
    report = {'model': SC_MODEL, 'scope': 'historical Stock SC4 public acceptance; live mapping separately required',
              'archive_root': str(SC_ACCEPTANCE), 'results_sha256': ref['sha256'], 'campaign_id': gate['campaign_id'],
              'invocation': identity['invocation'], 'recipe_sha256': launch['config']['sha256'],
              'launcher_sha256': launch['launcher']['sha256'], 'effective': effective, 'rows': []}
    for seed in SEEDS:
        row = rows[f'S128-AB-{seed}']
        calls = _panel(_sc_exchanges(a, row))
        _need(len(calls) == 2, 'ambiguous SC4 AB generations')
        previous = None
        for variant, call in zip('AB', calls, strict=True):
            g = a.load(f'context/{variant}-{seed}-generator.json')
            s = row['evidence'][variant]
            _need(s['response'] == call[3], 'SC4 acceptance response does not match wire artifact')
            record, answer = _answer(g, SC_MODEL, seed, variant, call, s, previous)
            report['rows'].append(dict(record, row_id=row['id']))
            previous = (g['request'], answer)
    row = rows['S128-C-17']
    calls = _panel(_sc_exchanges(a, row))
    c = row['evidence']
    _need(len(calls) == 1 and calls[0][1:3] == (c['count'], c['status']), 'SC4 overflow summary mismatch')
    report['overflow'] = _overflow(a.load('context/C-17-generator.json'), SC_MODEL, calls[0], c['overflow'])
    return dict(report, status='historical_verified', files_sha256=a.files)


def _diagnostic(exc):
    # Do not serialize raw exception bodies, dictionary keys, local request
    # contents or values possibly derived from a private configuration.
    return str(exc) if isinstance(exc, EvidenceError) else type(exc).__name__


def historical_evidence():
    """Failures are independent; one engine's evidence cannot fill the other's panel."""
    report = {'schema_version': 1}
    for engine, inspect in [('iq3', _iq3_history), ('sc4', _sc4_history)]:
        try:
            report[engine] = inspect()
        except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError, ev.EvaluationError) as exc:
            report[engine] = {'status': 'historical_unverified', 'reason': _diagnostic(exc)}
    return report


def bind_sc4(report, served_model, recipe):
    """Bind a guard-verified live B selection to historical acceptance (not a new inference)."""
    archived = report['sc4']
    if (archived.get('status') != 'historical_verified' or served_model != SC_MODEL or not isinstance(recipe, dict)
            or recipe.get('recipe_sha256') != archived['recipe_sha256'] or recipe.get('effective') != archived['effective']):
        return {'status': 'historical_unverified', 'reason': 'missing/mismatched admitted SC4 identity or effective recipe'}
    return {'status': 'historical_verified', 'served_model': served_model, 'recipe_sha256': archived['recipe_sha256'],
            'effective': archived['effective'], 'results_sha256': archived['results_sha256'],
            'scope': 'historical Stock SC4 single-request proof for matched model and recipe; not a fresh live probe'}


def prepare_request(report):
    """Reopen exactly the sealed, passed native A-17; return only the translated payload."""
    iq = report['iq3']
    _need(iq.get('status') == 'historical_verified' and iq.get('archive_seal_sha256') == IQ_SEAL
          and _digest(iq['files_sha256']) == IQ_SEAL, 'unverified native archive')
    rows = [r for r in iq['rows'] if (r['seed'], r['variant']) == (17, 'A')]
    _need(len(rows) == 1, 'missing or ambiguous A-17 generator')
    row = rows[0]
    path = Path('context/rows.jsonl.artifacts') / row['episode_id'] / 'A-generator.json'
    _need(str(path) == row['generator_path'] and row['generator_sha256'] == iq['files_sha256'][str(path)],
          'unbound A-17 archive path')
    g = _Archive(IQ_ARCHIVE).load(path, pin=row['generator_sha256'])
    _native_generator(g, IQ_MODEL, 17, 'A', row['request_sha256'], row['count_tokens'])
    payload = _payload(g['request'])
    _need(_sha(ev.encode(payload)) == iq['openai_request_sha256'], 'translated request digest mismatch')
    return payload


def validate_response(payload, report, parsed_result, events):
    """Judge _primary's parsed SSE result. Missing evidence is never inferred."""
    result = parsed_result
    usage = result.get('usage') or {}
    receipt = {'passed': False, 'status': 'unverified', 'reason': None,
               'request_sha256': _sha(ev.encode(payload)), 'model': None,
               'finish_reason': result.get('finish_reason'), 'prompt_tokens': None,
               'requested_output_tokens': BUDGET, 'completion_tokens': None, 'cached_tokens': None,
               'ttft_s': result.get('first_answer_s'), 'wall_s': result.get('wall_s')}
    try:
        iq = report['iq3']
        _need(iq.get('status') == 'historical_verified' and receipt['request_sha256'] == iq['openai_request_sha256'],
              'request differs from verified A-17 translation')
        _need(events and events[-1]['data'] == '[DONE]', 'missing complete SSE evidence')
        episode._verify_identity(events, IQ_MODEL)
        specified = [ev.strict_json(e['data']) for e in events if e['data'] not in ('', '[DONE]')]
        _need(any(e.get('choices') for e in specified) and all(e.get('model', IQ_MODEL) == IQ_MODEL for e in specified),
              'missing or conflicting SSE identity')
        receipt['model'] = IQ_MODEL
        _need(isinstance(usage, dict), 'missing usage')
        prompt, output = usage.get('prompt_tokens'), usage.get('completion_tokens')
        _need(type(prompt) is int and prompt > 0 and type(output) is int and 0 < output <= BUDGET,
              'absent or invalid prompt/completion usage')
        receipt.update(prompt_tokens=prompt, completion_tokens=output)
        _need('total_tokens' not in usage or type(usage['total_tokens']) is int and usage['total_tokens'] == prompt + output,
              'inconsistent total usage')
        details = usage.get('prompt_tokens_details')
        _need(details is None or isinstance(details, dict), 'invalid prompt token details')
        cached = [v for v in ((details or {}).get('cached_tokens'), usage.get('cached_tokens'),
                              usage.get('cache_read_input_tokens'), (result.get('timings') or {}).get('cache_n')) if v is not None]
        _need(all(type(v) is int and 0 <= v <= prompt and v == cached[0] for v in cached), 'invalid cached-token observation')
        receipt['cached_tokens'] = cached[0] if cached else None
        ttft, wall = receipt['ttft_s'], receipt['wall_s']
        _need(all(type(v) in (float, int) and math.isfinite(v) for v in (ttft, wall)) and 0 <= ttft <= wall <= 600,
              'missing or out-of-deadline timing')
        _need(abs(prompt - TARGET) <= 64 and prompt + BUDGET <= WINDOW, 'wire prompt outside near-boundary range')
        receipt['status'] = 'failed'
        _need(result['finish_reason'] == 'stop' and result['tool_calls'] == [] and not result['reasoning_content'],
              'not a normal no-tools answer with thinking disabled')
        answer = result['content']
        receipt['answer_sha256'] = _sha(answer.encode())
        _need(ev.strict_json(answer) == _expected(17, 'A'), 'active record or source citation mismatch')
        receipt.update(passed=True, status='passed')
    except (ValueError, KeyError, AttributeError, TypeError, episode.Failure, ev.EvaluationError) as exc:
        receipt['reason'] = _diagnostic(exc)
    return receipt


def self_check():
    """Use real sealed archives and _primary's ordinary parser; never open a socket."""
    from email.message import Message

    report = historical_evidence()
    for engine in ('iq3', 'sc4'):
        _need(report[engine]['status'] == 'historical_verified',
              f'{engine} archive self-check: ' + report[engine].get('reason', 'not verified'))
        _need(len(report[engine]['rows']) == 6 and report[engine]['overflow']['status'] == 400,
              'missing historical panel or overflow')
    sc = report['sc4']
    recipe = {'recipe_sha256': sc['recipe_sha256'], 'effective': sc['effective']}
    _need(bind_sc4(report, SC_MODEL, recipe)['status'] == 'historical_verified'
          and bind_sc4(report, IQ_MODEL, recipe)['status'] == 'historical_unverified'
          and bind_sc4(report, SC_MODEL, dict(recipe, effective={}))['status'] == 'historical_unverified',
          'live SC4 archive linkage not exclusive')
    payload = prepare_request(report)
    row = next(r for r in report['iq3']['rows'] if (r['seed'], r['variant']) == (17, 'A'))
    g = _Archive(IQ_ARCHIVE).load(row['generator_path'], pin=row['generator_sha256'])
    altered = dict(g, request=dict(g['request'], messages=[{'role': 'user', 'content': 'cut'}]))
    try:
        _native_generator(altered, IQ_MODEL, 17, 'A', row['request_sha256'], row['count_tokens'])
    except EvidenceError:
        pass
    else:
        raise AssertionError('modified generator accepted')

    answer = _expected(17, 'A')
    valid_usage = {'prompt_tokens': TARGET, 'completion_tokens': 300, 'total_tokens': TARGET + 300}
    text = ev.encode(answer).decode()
    headers = Message()
    headers['Content-Type'] = 'text/event-stream'

    class Stream(io.BytesIO):
        status = 200

    class LocalStream:
        def __init__(self, event):
            self.event = event

        def open(self, request, timeout):
            _need(timeout == 600 and request.data == ev.encode(payload), 'fixture and _primary wire bytes differ')
            response = Stream(b'data: ' + ev.encode(self.event) + b'\n\ndata: [DONE]\n\n')
            response.headers = headers
            return response

    def trial(content=text, usage=valid_usage, finish='stop', model=IQ_MODEL, sent=payload):
        event = {'model': model, 'choices': [{'index': 0, 'delta': {'content': content}, 'finish_reason': finish}]}
        if usage is not None:
            event['usage'] = usage
        result, events = episode._primary(LocalStream(event), payload['model'], 'offline', payload['messages'],
                                          payload['seed'], payload['max_tokens'], 600, None, episode._no_tools)
        return validate_response(sent, report, result, events)

    good = trial()
    _need(good['passed'] and good['cached_tokens'] is None and good['prompt_tokens'] == TARGET,
          'valid SSE failed or missing cache observation fabricated')
    _need(trial(usage=dict(valid_usage, prompt_tokens_details={'cached_tokens': 7}))['cached_tokens'] == 7,
          'observed cache usage lost')
    wrong_citation = dict(answer, K3=dict(answer['K3'], source='drafts/K3'))
    for reason, args in [
        ('modified request', {'sent': dict(payload, messages=payload['messages'][:1])}),
        ('abnormal finish', {'finish': 'length'}),
        ('missing usage', {'usage': None}),
        ('mis-sized prompt', {'usage': {'prompt_tokens': TARGET - 65, 'completion_tokens': 2}}),
        ('boolean usage', {'usage': dict(valid_usage, completion_tokens=True)}),
        ('wrong total', {'usage': dict(valid_usage, total_tokens=50)}),
        ('unparseable JSON', {'content': text + ' commentary'}),
        ('duplicate JSON key', {'content': '{"K0":null,' + text[1:]}),
        ('wrong citation', {'content': ev.encode(wrong_citation).decode()}),
    ]:
        _need(not trial(**args)['passed'], reason + ' passed near-boundary validation')
    try:
        trial(model='strata-iq3')
    except ev.EvaluationError as exc:
        _need(exc.kind == 'identity', 'wrong SSE model not classified as identity failure')
    else:
        raise AssertionError('wire alias accepted as returned model')
    return {'archives': ['historical_verified', 'historical_verified'], 'positive_wire_response': True,
            'wrong_usage_identity_request_citation_finish_rejected': True, 'live_endpoints_contacted': 0}
