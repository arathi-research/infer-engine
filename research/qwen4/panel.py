#!/usr/bin/env python3
"""One selected one-slot Qwen4 generation, no service management. Usage: panel.py NEW.json"""
import ast
import hashlib
import http.client
import importlib
import json
import math
import operator
import os
import re
import secrets
import signal
import statistics
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

MODEL = 'qwen4-35b-a3b'
CONTEXT = 131072
SCRIPTS = str(Path.home() / 'dev/infer-server/scripts')
CAP = 384
SEED = 173
MAX_BODY = 1 << 20


class Invalid(Exception):
    """Only fixed diagnostics, never request bodies, service replies or credentials."""


def need(ok, why):
    if not ok:
        raise Invalid(why)


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def message(role, content):
    return {'role': role, 'content': content}


def request(messages, **fields):
    return dict(model=MODEL, messages=messages, temperature=0, seed=SEED, max_tokens=CAP,
                stream=True, stream_options={'include_usage': True}, cache_prompt=False,
                chat_template_kwargs={'enable_thinking': False}, **fields)


# Integer functions are real generated artifacts. Never import, compile, eval or execute them.
# Parse and interpret only the small integer language specified in the prompts.
LANG = ('Return only the requested Python function, without commentary. Use integer parameters and an integer '
        'return value. You may use local variables, assignment, if/elif/else, return, conditional expressions, '
        'comparisons, Boolean operators, +, -, *, //, %, min, max and abs. No imports, loops or other calls. ')
TASKS = (
    ('overlap', ('a', 'b', 'c', 'd'),
     'Implement overlap(a, b, c, d). Each pair (a,b) and (c,d) denotes the inclusive integer interval '
     'between its endpoints, in either order. Return the number of common integers, zero if disjoint.',
     [(a, b, c, d) for a, b in ((-5, 2), (7, 3), (0, 0), (12, -9))
      for c, d in ((-8, -5), (1, 4), (9, 6), (0, 0), (10, 14), (3, -3))],
     lambda a, b, c, d: len(set(range(min(a, b), max(a, b)+1)) & set(range(min(c, d), max(c, d)+1)))),
    ('shipping', ('grams', 'express'),
     'Implement shipping(grams, express), in cents. For nonpositive weight return 0. For positive weight '
     'the first 500 grams cost 240; every STARTED additional 250 grams costs 35. Express (1 vs 0) adds '
     '120 cents exactly once, only for a positive weight.',
     [(g, e) for g in (-1, 0, 1, 499, 500, 501, 749, 750, 751, 9999) for e in (0, 1)],
     lambda g, e: 0 if g <= 0 else 240 + 35 * max(0, (g-251)//250) + 120*e),
    ('remaining', ('capacity', 'used', 'reserve'),
     'Implement remaining(capacity, used, reserve). Clamp capacity to at least zero, used to the inclusive '
     'range [0, clamped capacity], and reserve to at least zero. Return the nonnegative number of units '
     'still usable after both used units and reserve have been subtracted.',
     [(c, u, r) for c in (-3, 0, 1, 12) for u in (-8, 0, 4, 12, 19) for r in (-3, 0, 2, 15)],
     lambda c, u, r: max(0, max(0, c) - max(u, 0) - max(r, 0))),
    ('fare', ('minutes', 'weekend'),
     'Implement fare(minutes, weekend) in cents. Nonpositive duration costs 0. The first 15 minutes '
     'are free. Beyond that, each STARTED 20-minute block costs 85 cents. On weekends (weekend=1) '
     'use 60 cents per block instead. In all cases cap the total charge at 425 cents.',
     [(m, w) for m in (-8, 0, 1, 15, 16, 34, 35, 36, 74, 115, 116, 155, 156, 450) for w in (0, 1)],
     lambda m, w: min(425, max(0, (m+4)//20) * (60 if w else 85))),
)
POLICY = ('# File: policy.txt\nNonpositive counts cost zero.\nThe first 8 items cost 11 cents each.\n'
          'Each remaining item costs 7 cents.\nCap the total price at 243 cents.\n')
TOOL = {'type': 'function', 'function': {'name': 'read_file', 'description': 'Read one workspace text file.',
        'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path'],
                       'additionalProperties': False}}}
TOOL_MESSAGES = [message('user', 'Read policy.txt using the read_file tool (path exactly policy.txt). '
                         'Then implement price(count) in cents according to the policy. ' + LANG)]
POLICY_TASK = ('price', ('count',), '', [(x,) for x in (-5, 0, 1, 7, 8, 9, 15, 29, 30, 31, 32, 99)],
               lambda x: min(243, 11 * max(0, min(8, x)) + 7 * max(0, x-8)))
BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.Gt: operator.gt,
       ast.LtE: operator.le, ast.GtE: operator.ge}


def bounded(value):
    need(type(value) in (bool, int) and value.bit_length() <= 96, 'integer outside language bounds')
    return value


def expr(node, env):
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant):
        return bounded(node.value)
    if isinstance(node, ast.BinOp):
        return bounded(BIN[type(node.op)](expr(node.left, env), expr(node.right, env)))
    if isinstance(node, ast.UnaryOp):
        return {ast.Not: operator.not_, ast.UAdd: operator.pos, ast.USub: operator.neg}[type(node.op)](expr(node.operand, env))
    if isinstance(node, ast.IfExp):
        return expr(node.body if expr(node.test, env) else node.orelse, env)
    if isinstance(node, ast.Compare):
        left = expr(node.left, env)
        for op, right_node in zip(node.ops, node.comparators):
            right = expr(right_node, env)
            if not CMP[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            result = expr(value, env)
            if bool(result) == isinstance(node.op, ast.Or):
                break
        return result
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        need(node.func.id not in env, 'shadowed function')
        return bounded({'min': min, 'max': max, 'abs': abs}[node.func.id](*(expr(a, env) for a in node.args)))
    raise Invalid('unsupported expression')


def block(statements, env):
    for stmt in statements:
        if isinstance(stmt, ast.Return):
            return expr(stmt.value, env)
        if isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
            value = expr(stmt.value, env)
            for target in stmt.targets:
                env[target.id] = value
        elif (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
              and isinstance(stmt.targets[0], (ast.Tuple, ast.List)) and isinstance(stmt.value, (ast.Tuple, ast.List))):
            targets = stmt.targets[0].elts
            need(len(targets) == len(stmt.value.elts) and all(isinstance(t, ast.Name) for t in targets),
                 'invalid parallel assignment')
            values = [expr(n, env) for n in stmt.value.elts]  # evaluate before writing: a,b = b,a
            env.update((t.id, v) for t, v in zip(targets, values))
        elif (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
              and isinstance(stmt.annotation, ast.Name) and stmt.annotation.id == 'int' and stmt.value is not None):
            env[stmt.target.id] = expr(stmt.value, env)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            env[name] = bounded(BIN[type(stmt.op)](env[name], expr(stmt.value, env)))
        elif isinstance(stmt, ast.If):
            result = block(stmt.body if expr(stmt.test, env) else stmt.orelse, env)
            if result is not None:
                return result
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            pass  # inert docstring
        else:
            raise Invalid('unsupported statement')
    return None


def code_score(text, task):
    name, args, _, cases, oracle = task
    try:
        source = text.strip()
        need(len(source) <= 8192, 'oversize program')
        fence = re.fullmatch(r'```(?:python|py)?\s*\n(.*?)\n```', source, re.I | re.S)
        root = ast.parse(fence.group(1) if fence else source)
        need(len(root.body) == 1 and sum(1 for _ in ast.walk(root)) <= 320, 'invalid module')
        fn = root.body[0]
        need(isinstance(fn, ast.FunctionDef) and fn.name == name and not fn.decorator_list, 'invalid definition')
        spec = fn.args
        need(not (spec.posonlyargs or spec.vararg or spec.kwonlyargs or spec.kwarg or spec.defaults)
             and tuple(a.arg for a in spec.args) == args, 'invalid signature')
        need(all(a is None or isinstance(a, ast.Name) and a.id == 'int'
                 for a in [fn.returns, *(p.annotation for p in spec.args)]), 'invalid annotation')
        outputs = [block(fn.body, dict(zip(args, c))) for c in cases]
        passed = sum(type(y) is int and y == oracle(*c) for y, c in zip(outputs, cases))
        return passed == len(cases), {'case_count': len(cases), 'passed': passed, 'outputs_sha256': digest(outputs)}
    except (Invalid, ArithmeticError, KeyError, ValueError, TypeError, SyntaxError, RecursionError):
        return False, {'case_count': len(cases), 'invalid_program': True}


class Client:
    def __init__(self):
        sys.path.insert(0, SCRIPTS)
        self.router = importlib.import_module('context-router')
        self.gen = self.router.local_generation(MODEL)
        self.key = None
        for path in (self.router.SGLANG_CONFIG, self.router.FALLBACK_CONFIG):
            try:
                value = json.loads(Path(path).read_text())['api_key']
                if isinstance(value, str) and value:
                    self.key = value
                    break
            except (OSError, KeyError, ValueError):
                pass
        need(self.key is not None, 'credential unavailable')

    def unchanged(self):
        need(self.router.local_generation(MODEL) == self.gen, 'selection generation changed')

    def send(self, conn, path, body):
        conn.request('POST' if body is not None else 'GET', path,
                     json.dumps(body).encode() if body is not None else None,
                     {'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json', 'Connection': 'close'})
        response = conn.getresponse()
        need(response.status == 200, f'{path} HTTP {response.status}')
        return response

    def native(self, path, body=None):
        # Only metadata/template/tokenizer: all generation goes through the picker.
        with closing(http.client.HTTPConnection('127.0.0.1', 8080, timeout=10)) as conn:
            self.unchanged()
            conn.auto_open = False
            conn.connect()
            self.router.require_local_peer(conn.sock, self.gen[1])
            self.unchanged()
            with self.send(conn, path, body) as response:
                raw = response.read(MAX_BODY + 1)
                need(len(raw) <= MAX_BODY, 'oversize metadata')
                return json.loads(raw)

    def idle(self):
        slots = self.native('/slots')
        need(len(slots) == 1 and slots[0]['id'] == 0 and slots[0]['n_ctx'] == CONTEXT
             and slots[0]['is_processing'] is False, 'expected one idle 131072 slot')

    def prompt_count(self, req):
        rendered = self.native('/apply-template', req)['prompt']
        need(type(rendered) is str and rendered, 'invalid chat template')
        tokens = self.native('/tokenize', {'content': rendered, 'add_special': True, 'parse_special': True})['tokens']
        need(type(tokens) is list and all(type(t) is int and t >= 0 for t in tokens), 'invalid tokenization')
        return len(tokens)

    def chat(self, req, row):
        self.unchanged()
        row['request_sha256'] = digest(req)
        with closing(http.client.HTTPConnection('127.0.0.1', 8090, timeout=90)) as conn:
            start = time.monotonic()
            with self.send(conn, '/v1/chat/completions', req) as response:
                need(response.headers.get_content_type() == 'text/event-stream', 'expected SSE response')
                content, reasoning, name, args, call_id = [], [], [], [], []
                first = finish = usage = timings = None
                size = 0
                model_seen = False
                tool_type = None
                while True:
                    line = response.readline(65537)
                    now = time.monotonic()
                    size += len(line)
                    need(line and len(line) <= 65536 and size <= MAX_BODY and now-start <= 120, 'incomplete or oversize stream')
                    line = line.strip()
                    if not line or line.startswith(b':'):
                        continue
                    need(line.startswith(b'data:'), 'invalid SSE framing')
                    data = line[5:].strip()
                    if data == b'[DONE]':
                        break
                    event = json.loads(data)
                    if 'model' in event:
                        need(event['model'] == MODEL, 'wrong streaming model')
                        model_seen = True
                    if event.get('usage') is not None:
                        usage = event['usage']
                    if event.get('timings') is not None:
                        timings = event['timings']
                    choices = event['choices']
                    need(type(choices) is list and len(choices) <= 1, 'unexpected choices')
                    for choice in choices:
                        need(choice['index'] == 0, 'unexpected choice index')
                        delta = choice.get('delta') or {}
                        if delta.get('content'):
                            content.append(delta['content'])
                            if first is None:
                                first = now
                        if delta.get('reasoning_content'):
                            reasoning.append(delta['reasoning_content'])
                        for tool in delta.get('tool_calls') or []:
                            need(tool['index'] == 0, 'multiple tool calls')
                            if tool.get('type'):
                                need(tool['type'] == 'function', 'unexpected tool type')
                                tool_type = 'function'
                            if tool.get('id'):
                                call_id.append(tool['id'])
                            fn = tool.get('function') or {}
                            if fn.get('name') or fn.get('arguments'):
                                if first is None:
                                    first = now
                                name.append(fn.get('name') or '')
                                args.append(fn.get('arguments') or '')
                        if choice.get('finish_reason') is not None:
                            need(finish is None, 'duplicate terminal choice')
                            finish = choice['finish_reason']
                row['wall_s'] = time.monotonic() - start
        need(model_seen and first is not None and type(finish) is str, 'missing model, visible output or finish')
        row['ttft_s'] = first - start
        row['finish'] = finish
        text, thinking, function, arguments, identifier = map(''.join, (content, reasoning, name, args, call_id))
        # Tool call IDs are opaque transport nonces, not generated semantics.
        row['output_sha256'] = digest([text, thinking, tool_type, function, arguments, finish])
        need(type(timings) is dict and type(usage) is dict, 'missing native usage/timings')
        for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            need(type(usage.get(k)) is int and usage[k] > 0, 'invalid usage counts')
        for k in ('cache_n', 'prompt_n', 'predicted_n'):
            need(type(timings.get(k)) is int and timings[k] >= (0 if k == 'cache_n' else 1), 'invalid timing counts')
        for k in ('prompt_ms', 'predicted_ms', 'prompt_per_second', 'predicted_per_second'):
            need(type(timings.get(k)) in (int, float) and math.isfinite(timings[k]) and timings[k] > 0, 'missing timing metric')
        cached = usage.get('prompt_tokens_details', {}).get('cached_tokens')
        need(type(cached) is int and cached == timings['cache_n'] and usage['prompt_tokens'] == cached + timings['prompt_n']
             and usage['completion_tokens'] == timings['predicted_n']
             and usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'], 'inconsistent native counts')
        row.update(usage={k: usage[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                   timings={k: timings[k] for k in ('cache_n', 'prompt_n', 'predicted_n', 'prompt_ms', 'predicted_ms',
                                                      'prompt_per_second', 'predicted_per_second')})
        need(cached == 0, 'backend reused prompt despite disabled cache')
        self.unchanged()
        return text, tool_type, function, arguments, identifier


def prefill_request(client):
    # First user tokens differ every arm; the rest is identical deterministic source-like text.
    # A unique fixed-word nonce prevents an accidentally hot 4K prefix even if cache policy drifts.
    words = 'red blue gray gold lime pink mint tan'.split()
    nonce = ' '.join(secrets.choice(words) for _ in range(24))
    fixture = ''.join(f'limit_{i} = min(count_{i}, {i+17})\n' for i in range(160))
    def build(pad):
        return request([message('user', nonce + '\nAudit record. The release tag is ZINC-720.\n' + fixture
                                + '# Padding:' + ' pad'*pad + '\nRepeat the release tag only.')])
    count = client.prompt_count(build(0))
    need(0 < count <= 4096, 'prefill base outside token budget')
    pad = 4096 - count
    req = build(pad)
    count = client.prompt_count(req)
    need(abs(count - 4096) <= 8, 'prefill tokenizer target missed')
    return req, count


def verify_code(output, row, task):
    text, *tool = output
    ok, behavior = code_score(text, task)
    row.update(correct=ok and not any(tool) and row['finish'] == 'stop', semantic=behavior)


def save(path, result):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def run(path, report):
    client = Client()
    report['invocation'] = client.gen[0]
    client.idle()
    caps = client.native('/props')
    need(caps['total_slots'] == 1 and caps['model_alias'] == MODEL and caps['is_sleeping'] is False
         and caps['default_generation_settings']['n_ctx'] == CONTEXT, 'unexpected model or context')
    def submit(req, row):
        report['stage'] = row['id']
        save(path, report)
        return client.chat(req, row)
    warm = report['warmup'] = {'id': 'warmup'}
    text, *tool = submit(request([message('user', 'What is 29 plus 18? Reply with the integer only.')]), warm)
    warm['correct'] = text.strip() == '47' and not any(tool) and warm['finish'] == 'stop'
    need(warm['correct'], 'warmup contract failed')
    samples = report['samples']
    for task in TASKS:
        row = {'id': task[0]}; samples.append(row)
        result = submit(request([message('user', LANG + task[2])]), row)
        verify_code(result, row, task)
    row = {'id': 'read-policy'}; samples.append(row)
    text, kind, name, raw, call_id = submit(request(TOOL_MESSAGES, tools=[TOOL]), row)
    try:
        # Disallow duplicate keys: there must be exactly one unambiguous grant.
        pairs = json.loads(raw, object_pairs_hook=lambda v: tuple(v))
    except (ValueError, RecursionError):
        pairs = None
    row['correct'] = bool(kind == 'function' and call_id and name == 'read_file' and pairs == (('path', 'policy.txt'),)
                          and row['finish'] == 'tool_calls')
    row['semantic'] = {'name': 'read_file', 'path': 'policy.txt'} if row['correct'] else {'grant': 'refused'}
    need(row['correct'], 'tool call did not satisfy read-only grant')
    with tempfile.TemporaryDirectory() as work:
        fixture = Path(work) / 'policy.txt'
        fixture.write_text(POLICY)
        tool_result = fixture.read_text()
    # Normalize the granted call, including its response-local ID, for a byte-identical continuation.
    call = {'id': 'call_policy', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{"path":"policy.txt"}'}}
    history = [*TOOL_MESSAGES, {'role': 'assistant', 'content': '', 'tool_calls': [call]},
               {'role': 'tool', 'tool_call_id': call['id'], 'content': tool_result}]
    row = {'id': 'implement-policy'}; samples.append(row)
    verify_code(submit(request(history, tools=[TOOL]), row), row, POLICY_TASK)
    probe = report['prefill_4k'] = {'id': 'prefill-4k'}
    req, probe['server_tokenizer_prompt_tokens'] = prefill_request(client)
    text, *tool = submit(req, probe)
    need(abs(probe['server_tokenizer_prompt_tokens'] - probe['usage']['prompt_tokens']) <= 1
         and abs(probe['timings']['prompt_n'] - 4096) <= 9, '4K fresh prefill count mismatch')
    probe['correct'] = text.strip() == 'ZINC-720' and not any(tool) and probe['finish'] == 'stop'
    client.idle()
    report['summary'].update(correct=len(samples) == 6 and all(s['correct'] for s in samples) and probe['correct'],
                             decode_tps=statistics.median(s['timings']['predicted_per_second'] for s in samples),
                             ttft_s=statistics.median(s['ttft_s'] for s in samples),
                             prefill_4k_tps=probe['timings']['prompt_per_second'], prefill_4k_ttft_s=probe['ttft_s'],
                             fingerprints=[s['output_sha256'] for s in samples],
                             semantic_fingerprints=[digest(s['semantic']) for s in samples])
    report['stage'] = 'complete'


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: panel.py NEW.json')
    path = Path(sys.argv[1])
    os.umask(0o077)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    report = dict(schema=1, model=MODEL, panel_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  started_ns=time.time_ns(), stage='admission', samples=[],
                  design={'seed': SEED, 'max_tokens': CAP, 'temperature': 0, 'cache_prompt': False,
                          'warmup_excluded': True, 'scored_count': 6},
                  summary=dict(correct=False, decode_tps=None, ttft_s=None, prefill_4k_tps=None,
                               prefill_4k_ttft_s=None, fingerprints=[], semantic_fingerprints=[]))
    def interrupted(*_):
        raise Invalid('panel interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        save(path, report)
        run(path, report)
    except (Exception, KeyboardInterrupt) as exc:
        report['error'] = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
    finally:
        report['finished_ns'] = time.time_ns()
        save(path, report)
    return 0 if report['summary']['correct'] and 'error' not in report else 1


if __name__ == '__main__':
    sys.exit(main())
