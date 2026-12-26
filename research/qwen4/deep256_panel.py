"""Deterministic, transport-independent Qwen4 256K coding and retention measurements."""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import math
import random
import re
import sys
import time
import os
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
TERMINAL = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/strata/repo/terminal')
TOKENIZER = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'models/Qwen4-35B-A3B-UD-IQ4_XS/strata-q4_lite/pack-trunk40/tokenizer')
CONTEXT = 262144
MODELS = ('qwen4-256k', 'qwen4-strata-256k')
GROWTH = (40000, 80000, 160000, 240000)
PRIMARY = ('code_decode_tps', 'cold_128k_ttft_s', 'continuation_240k_wall_s', 'cached_ttft_s')


def _local(name, root):
    file = root.joinpath(*name.split('.')).with_suffix('.py')
    if name in sys.modules and Path(sys.modules[name].__file__).resolve() != file:
        raise ImportError('wrong module origin: ' + name)
    sys.path.insert(0, str(root))
    try:
        mod = importlib.import_module(name)
    finally:
        sys.path.pop(0)
    if Path(mod.__file__).resolve() != file:
        raise ImportError('wrong module origin: ' + name)
    return mod


panel = _local('panel', HERE)
Invalid, need, digest, message = panel.Invalid, panel.need, panel.digest, panel.message


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        need(key not in obj, 'duplicate JSON key')
        obj[key] = value
    return obj


def _json(text):
    try:
        return json.loads(text, object_pairs_hook=_unique, parse_constant=lambda _: need(False, 'invalid number'))
    except (ValueError, RecursionError, TypeError):
        raise Invalid('invalid JSON') from None


def _count(obj, key, minimum=0):
    n = obj.get(key) if isinstance(obj, dict) else None
    need(type(n) is int and n >= minimum, 'invalid native ' + key)
    return n


def native_counts(usage, timings, *, profile=None):
    prompt = _count(usage, 'prompt_tokens', 1)
    completion = _count(usage, 'completion_tokens', 1)
    context = profile.context if profile else CONTEXT
    need(prompt + completion == _count(usage, 'total_tokens') <= context, 'inconsistent usage')
    # Strata synthesizes usage.cached_tokens=0 even when request_timings has no native evidence.
    cached = _count(timings, 'cache_n')
    need(_count(timings, 'prompt_n') + cached == prompt, 'inconsistent prompt work')
    need(_count(timings, 'predicted_n') == completion, 'inconsistent output work')
    if 'prompt_tokens_details' in usage:
        need(_count(usage['prompt_tokens_details'], 'cached_tokens') == cached, 'conflicting cache counts')
    return prompt, completion, cached


def _events(response):
    need(response.status == 200 and response.getheader('Content-Type', '').split(';')[0].strip().lower()
         == 'text/event-stream', 'not an SSE success')
    size = 0
    for raw in response:
        size += len(raw)
        need(size <= 32 << 20 and raw.endswith(b'\n'), 'oversize or incomplete stream')
        line = raw.rstrip(b'\r\n')
        if not line or line.startswith(b':'):
            continue
        need(line.startswith(b'data:'), 'unexpected SSE field')
        data = line[5:].strip()
        if data == b'[DONE]':
            return
        event = _json(data)
        need(isinstance(event, dict) and 'error' not in event and not event.get('strata_rejected_tool_calls')
             and not event.get('strata_unread_tool_markup'), 'invalid stream event')
        yield event
    raise Invalid('missing [DONE]')


# Six 8-character chunks can be one ordinary comment rule. Only collapse
# standalone rules of bounded width; keep a full phrase so repeated lines
# still trip the loop detector. Never modify the answer used for grading.
_COMMENT_RULE = re.compile(r'^([ \t]*(?:#|//|--|;)[ \t]*)([=~_*-])\2{47,119}(?=[ \t]*\r?$)', re.M)
# Aligned continuations can start with six or more eight-space chunks. Keep
# internal whitespace, whitespace-only lines and unbounded padding detectable.
_CONTINUATION_INDENT = re.compile(r'^[ \t]{48,120}(?=\S)', re.M)


def _loop(text):
    if len(text) < 48:
        return False
    scan = _CONTINUATION_INDENT.sub(' ' * 8, text)
    scan = _COMMENT_RULE.sub(lambda match: match[1] + match[2] * 8, scan)
    return (re.search(r'(\S)\1{63}', scan) is not None or
            re.search(r'(.{8,192})\1{5}', scan, re.S) is not None or
            (len(text) >= 512 and len(set(text.split())) < 8))


def sse(response, started, *, profile=None):
    """Consume one native OpenAI stream. Caller owns the connection and the monotonic start."""
    content, reasoning, arguments = [], [], []
    model = cid = first = visible = end = finish = usage = timings = None
    call_id = name = ''
    chars_30 = chars = 0
    for event in _events(response):
        now = time.monotonic()
        if model is None:
            model, cid = event.get('model'), event.get('id')
        need((model == profile.model if profile else model in MODELS)
             and event.get('model') == model and isinstance(cid, str) and cid.strip()
             and event.get('id') == cid, 'wrong model or stream identity')
        if event.get('timings') is not None:
            need(timings is None, 'duplicate timings')
            timings = event['timings']
        if event.get('usage') is not None:
            need(usage is None, 'duplicate usage')
            usage = event['usage']
        choices = event.get('choices')
        if choices == []:
            need(finish and event.get('usage') is not None, 'unexpected empty choices')
            continue
        need(finish is None and isinstance(choices, list) and len(choices) == 1, 'unexpected choice')
        ch = choices[0]
        need(_count(ch, 'index') == 0, 'wrong choice index')
        delta = ch.get('delta')
        need(isinstance(delta, dict) and delta.get('role', 'assistant') == 'assistant'
             and set(delta) <= {'role', 'content', 'reasoning_content', 'tool_calls'}, 'invalid delta')
        text, thought = delta.get('content', ''), delta.get('reasoning_content', '')
        need(isinstance(text, str) and isinstance(thought, str), 'non-text delta')
        calls = delta.get('tool_calls', [])
        need(isinstance(calls, list) and len(calls) <= 1, 'duplicate tool calls')
        if calls:
            call = calls[0]
            need(_count(call, 'index') == 0 and isinstance(call.get('function'), dict), 'wrong call index')
            fn = call['function']
            if not call_id:
                call_id, name = call.get('id'), fn.get('name')
                need(call.get('type') == 'function' and isinstance(call_id, str) and call_id.strip()
                     and isinstance(name, str) and name.strip(), 'missing tool identity')
            else:
                need('id' not in call and 'name' not in fn and 'type' not in call, 'duplicate tool identity')
            need(isinstance(fn.get('arguments'), str), 'missing tool arguments')
            arguments.append(fn['arguments'])
        if first is None and (text or thought or calls):
            first = now
        if text:
            if visible is None:
                visible = now
            content.append(text)
            chars += len(text)
            if now - first <= 30:
                chars_30 = chars
        if thought:
            reasoning.append(thought)
        if ch.get('finish_reason') is not None:
            finish, end = ch['finish_reason'], now
            need(finish in ('stop', 'length', 'tool_calls'), 'invalid finish')
        need(event.get('usage') is None or finish is not None, 'premature usage')
    wall = time.monotonic() - started
    need(first is not None and end is not None and started < first <= end, 'missing output or finish')
    prompt, completion, cached = native_counts(usage, timings, profile=profile)
    text, thought, args = ''.join(content), ''.join(reasoning), ''.join(arguments)
    need(bool(call_id) == (finish == 'tool_calls'), 'unfinished tool call')
    if call_id:
        need(isinstance(_json(args), dict), 'invalid tool arguments')
    else:
        need(text.strip(), 'missing visible answer')
    need(not _loop(text) and not _loop(thought), 'repetitive output')
    decode = end - first
    need(completion == 1 or decode > 0, 'invalid decode interval')
    return dict(model=model, content=text, reasoning=thought, tool_name=name, tool_args=args,
                call_id=call_id, finish=finish, usage=usage, timings=timings, prompt_tokens=prompt,
                completion_tokens=completion, cached_tokens=cached, ttft_s=first-started,
                visible_ttft_s=visible-started if visible is not None else None,
                wall_s=wall, decode_s=decode, chars_30=chars_30,
                wall_decode_tps=(completion-1)/decode if completion > 1 else None,
                wall_prefill_tps=prompt/(first-started) if not cached else None)


def _body(messages, budget, *, tools=False, checkpoint=False, reuse=False):
    req = dict(messages=messages, temperature=0, seed=panel.SEED, max_tokens=budget,
               chat_template_kwargs={'enable_thinking': False}, cache_prompt=reuse,
               strata_checkpoint=checkpoint)
    if tools:
        req['tools'] = [panel.TOOL]
    return req


def _salt(tag):
    return digest([panel.SEED, tag])[:12].upper()


def _user(text):
    return message('user', text)


CODE = ('Return a Python 3 source file, parsed directly by ast.parse. Implement a thread-safe LRU cache '
        'with TTL expiration and O(1) get/put operations. Use OrderedDict as the doubly linked list, '
        'a lock and monotonic time. Define only __init__, get and put, in that order. Keep it under '
        '220 tokens. Start with imports and stop after put. No Markdown, explanations or examples.')
PROSE = ('Explain how a B-tree handles page splits during concurrent reads and writes in about '
         '180 words of clear technical prose. No bullet lists. Finish within the 320-token output budget.')


def _short_request(name, task):
    return _body([_user(f'Run {_salt(name)}. '+task)], 320)


class Fixtures:
    def __init__(self):
        if 'serve' in sys.modules:
            need(Path(sys.modules['serve'].__file__).resolve().parent == TERMINAL/'serve', 'wrong serve package')
        self.frontend = _local('serve.frontend', TERMINAL)
        # The host interpreter supplies Jinja; regex is installed in the packer's matching CPython venv.
        version = f'python{sys.version_info.major}.{sys.version_info.minor}'
        sys.path.append(str(TERMINAL.parents[1]/'pack-venv/lib'/version/'site-packages'))
        try:
            st = _local('strata_tokenizer', TERMINAL/'tools')
        finally:
            sys.path.pop()
        self.template = self.frontend.ChatTemplate(TOKENIZER/'chat_template.jinja')
        vocab = json.loads((TOKENIZER/'vocab.json').read_text())
        tokens = [None] * len(vocab)
        for token, index in vocab.items():
            tokens[index] = token
        cfg = json.loads((TOKENIZER/'tokenizer.json').read_text())
        self.tok = st.Tokenizer(tokens, (TOKENIZER/'merges.txt').read_text().split('\n'),
                                json.loads((TOKENIZER/'token_type.json').read_text()), cfg['pre'],
                                cfg.get('special_ids') or None, normalizer=cfg.get('normalizer'))
        files = [Path(__file__), Path(panel.__file__), Path(st.__file__), Path(self.frontend.__file__),
                 TERMINAL/'serve/toolformat.py', *(TOKENIZER/name for name in
                 ('chat_template.jinja', 'merges.txt', 'vocab.json', 'token_type.json', 'tokenizer.json'))]
        self.digest = digest([hashlib.sha256(p.read_bytes()).hexdigest() for p in files])
        # The source log of build_24k_bundle, without its random salt, stage imports or estimated sizing.
        def log(i):
            return (f'2026-12-04T15:{i//60%60:02d}:{i%60:02d}Z DEBUG worker_0 req_id=abce_{i:05d} '
                    f'handler=batch_step_{i%12:02d} slot=0 latency_ms={18+i*7%95:03d} queue={i%5} status=200 ok=true\n')
        self.line_tokens = len(self.tok.encode(log(0)))
        self.lines = ''.join(log(i) for i in range(CONTEXT//self.line_tokens+1))
        self.width = len(log(0))
        self.counts = {}
        self.holdouts = _holdouts()
        self.budgets = {}
        for name, task in self.holdouts.items():
            example = json.dumps(_expected(task))
            n = len(self.tok.encode(example)) + 320  # function, fences and whitespace allowance
            need(n <= 2048, 'holdout answer exceeds budget')
            self.budgets[name] = 1024 if n <= 1024 else 2048

    def render(self, body):
        msgs, tools, kwargs = self.frontend.openai_to_messages(body)
        return self.template.render(msgs, tools=tools, **kwargs)

    def measure(self, body):
        rendered = self.render(body)
        key = hashlib.sha256(rendered.encode()).hexdigest()
        if key not in self.counts:
            self.counts[key] = len(self.tok.encode(rendered, parse_special=True))
        return key, self.counts[key]

    def bundle(self, tokens, header, marks, question):
        """Place records by token depth within one new user turn; exact final render is checked before use."""
        n = len(self.tok.encode(header))
        cursor = 0
        parts = [header]
        for frac, text in [*marks, (1, question)]:
            text_n = len(self.tok.encode(text))
            upto = round(tokens*frac) - (text_n if frac == 1 else 0)
            rows = max(0, (upto-n)//self.line_tokens)
            parts.append(self.lines[cursor:cursor+rows*self.width])
            cursor += rows*self.width
            n += rows*self.line_tokens
            if frac == 1:
                pad = upto - n
                need(0 <= pad < self.line_tokens, 'insufficient bundle space')
                parts.append(' pad'*pad)
            parts.append(text)
            n += text_n
        return ''.join(parts)

    def needle(self, target, tag, *, checkpoint=False):
        pairs = [(_salt(f'{tag}:key:{i}'), _salt(f'{tag}:value:{i}')) for i in range(3)]
        marks = [(frac, f'\nDEPLOYMENT {key}: verification key {value}\n')
                 for frac, (key, value) in zip((.05, .50, .95), pairs)]
        ask = '\nReturn only the three verification keys, separated by single spaces, for deployments in order: '
        keys = ' '.join(k for k, _ in pairs)
        answer = ' '.join(v for _, v in pairs)
        text = self.bundle(target-12, _salt(tag)+'\nArchive.\n', marks, ask+keys)
        return _body([_user(text)], 128, checkpoint=checkpoint), answer

    def code(self, target, tag, *, checkpoint=False):
        text = self.bundle(target-12, _salt(tag)+'\nRepository logs.\n', [], '\nEnd of logs. '+CODE)
        return _body([_user(text)], 320, checkpoint=checkpoint)


def fixtures():
    return Fixtures()


# Rule cards and their replacements are interleaved into the growing repo, not the tuning workload.
RULES = (
    'overlap(a,b,c,d): Count integers common to two inclusive intervals; endpoints within each pair are unordered.',
    'shipping(grams,express): nonpositive grams cost 0. First 500 grams cost 247, each started extra 225 grams '
    'costs 37, and express=1 adds 115 once for positive weight.',
    'remaining(capacity,used,reserve): clamp capacity to at least 0, used to [0,capacity], and reserve to '
    'at least 0. Return nonnegative remaining capacity after used, reserve and a separate safety buffer of 4.',
    'fare(minutes,weekend): first 13 minutes free. Each started 17 minutes beyond costs 71 on weekdays, '
    '53 instead for weekend=1. Nonpositive minutes free. Cap total at 410.',
    'price(count): nonpositive count costs 0; first 11 units cost 13 each and further units 6 each. Cap at 295.',
    'backoff(base,attempt,jitter): add nonnegative base, nonnegative attempt times the retry increment, '
    'and signed jitter. Clamp result to [0,310].',
)
CORRECTIONS = (
    'overlap: exclude each upper endpoint; include each lower endpoint.',
    'shipping: change first weight threshold to 575 grams, no other change.',
    'remaining: replace safety buffer by 7 in addition to the reserve parameter.',
    'fare: replace total cap by 352 on all days.',
    'price: replace the size of the first tier by 9 units.',
    'backoff: replace the cap by 265.',
)
RETRY_INCREMENT = 19


def _holdouts():
    def cases1(values, flags):
        return [(x, y) for x in values for y in flags]

    def overlap(a, b, c, d):
        return len(set(range(min(a, b), max(a, b))) & set(range(min(c, d), max(c, d))))

    def shipping(g, e):
        return 0 if g <= 0 else 247 + math.ceil(max(0, g-575)/225)*37 + 115*e

    def remaining(c, u, r):
        size = max(c, 0)
        free = size - min(size, max(u, 0))
        return max(free-max(r, 0)-7, 0)

    def fare(m, w):
        return min(352, math.ceil(max(m-13, 0)/17)*(53 if w else 71))

    def price(x):
        return min(295, sum(13 if i < 9 else 6 for i in range(x)))

    def backoff(b, a, j):
        return min(265, max(0, max(0, b)+max(0, a)*RETRY_INCREMENT+j))

    # First 32 rows are requested as examples. The additional boundaries stay private to code_score.
    def task(fn, args, cases):
        need(len(set(cases[:32])) == 32 and len(cases) > 32, 'holdout coverage missing')
        return (fn.__name__, tuple(args.split()), '', cases, fn)

    rows = [
        task(overlap, 'a b c d',
             [(a, b, c, d) for a, b in ((-4, 3), (6, 2), (0, 0), (1, -6), (7, 8))
              for c, d in ((-8, -4), (0, 0), (3, 5), (2, 4), (4, 3), (6, -8), (9, 7), (0, 1))]),
        task(shipping, 'grams express',
             cases1((-5, 0, 1, 499, 500, 501, 574, 575, 576, 799, 800, 801, 1024, 1025, 1026, 9000,
                     1249, 1250, 1251), (0, 1))),
        task(remaining, 'capacity used reserve',
             [(c, u, r) for u, r in ((0, 0), (-1, 1), (4, -2), (12, 4), (55, 10), (6, 3))
              for c in (-3, 0, 6, 7, 8, 11, 12, 23)]),
        task(fare, 'minutes weekend',
             cases1((-2, 0, 1, 12, 13, 14, 29, 30, 31, 80, 81, 82, 114, 115, 116, 333, 97, 98, 99), (0, 1))),
        task(price, 'count', [(x,) for x in (-7, -1, 0, *range(1, 22), 36, 37, 38, 39, 40, 41, 90, 600, 51, 52, 53)]),
        task(backoff, 'base attempt jitter',
             [(b, a, j) for b, a in ((-5, -1), (0, 0), (1, 1), (246, 1), (18, 13), (300, -5), (3, 16))
              for j in (-400, -1, 0, 1, 8, 45)]),
    ]
    return {t[0]: t for t in rows}


def _expected(task):
    return [[list(case), task[4](*case)] for case in task[3][:32]]


def _challenge(task):
    return (f'Using the repository rule cards and latest corrections, implement {task[0]}({", ".join(task[1])}). '
            'Use only the conversation, without calling tools. '
            + panel.LANG.split('. ', 1)[1] +
            'Output exactly two fenced blocks: first ```python with the function, then ```json containing '
            'an array of 32 [inputs,expected_integer] pairs. Each inputs is an array, in this exact order: '
            + json.dumps(task[3][:32], separators=(',', ':')))


def grade_holdout(text, task):
    match = re.fullmatch(r'```(?:python|py)\s*\n(.*?)\n```\s*```json\s*\n(.*?)\n```', text.strip(), re.I | re.S)
    if not match:
        return False, {'format': False}
    ok, detail = panel.code_score(match[1], task)
    try:
        # JSON true, 1.0 and 1 must not compare equal.
        detail['examples'] = digest(_json(match[2])) == digest(_expected(task))
    except (Invalid, ValueError, RecursionError):
        detail['examples'] = False
    return ok and detail['examples'], detail


def _grant(row, path):
    return (row['tool_name'] == 'read_file' and _json(row['tool_args']) == {'path': path}
            and bool(row['call_id'].strip()) and row['finish'] == 'tool_calls' and not row['content'].strip())


def _tool_pair(row, result):
    return [{'role': 'assistant', 'content': None, 'tool_calls': [{
        'id': row['call_id'], 'type': 'function',
        'function': {'name': row['tool_name'], 'arguments': row['tool_args']}}]},
        {'role': 'tool', 'tool_call_id': row['call_id'], 'content': result}]


def _check_ids(messages, expected):
    calls, pending = [], None
    for m in messages:
        if pending is not None:
            need(m['role'] == 'tool' and m.get('tool_call_id') == pending, 'wrong tool response ID')
            pending = None
        elif m.get('tool_calls'):
            need(m['role'] == 'assistant' and len(m['tool_calls']) == 1, 'duplicate history tool call')
            pending = m['tool_calls'][0].get('id')
            need(pending and pending not in calls, 'duplicate history tool ID')
            calls.append(pending)
        else:
            need(m['role'] != 'tool', 'orphan tool response')
    need(pending is None and calls == expected, 'tool history drift')


def _archive_reply(actual, expected):
    # Preserve the raw answer in the evidence, but don't let formatting change
    # the next turn's token count, bundle contents or paired prompt hash.
    try:
        parsed = _json(actual)
        if digest(parsed) == digest(expected):
            return json.dumps({key: parsed[key] for key in expected}, indent=2)
    except (Invalid, ValueError, RecursionError):
        return None


def _answer(actual, expected):
    if isinstance(expected, str):
        return actual.strip() == expected
    return _archive_reply(actual, expected) is not None


def _sustained(row, kind):
    text = row['content'].strip()
    if row['completion_tokens'] < 128:
        return False
    if kind == 'prose':
        return len(text.split()) >= 100 and re.search(r'\bsplit\w*\b', text, re.I) is not None
    match = re.fullmatch(r'```(?:py|python)?\s*\n(.*?)\n```', text, re.I | re.S)
    try:
        tree = ast.parse(match[1] if match else text)
    except (SyntaxError, ValueError, RecursionError):
        return False
    return any(isinstance(c, ast.ClassDef) and {'get', 'put'} <= {
        method.name for method in c.body if isinstance(method, ast.FunctionDef)} for c in tree.body)


def _facts():
    return (dict(bug_code='BUG_CFG_'+_salt('bug'), file='services/worker_0.yaml', field='retry_backoff_ms'),
            dict(region='REGION_'+_salt('region'), retry_increment=11),
            dict(audit_token='AUDIT_TOKEN_'+_salt('audit')),
            dict(retry_increment=RETRY_INCREMENT, release='REL_'+_salt('release')))


def _growth_history():
    # Keep one stable system prefix across extraction, tool use and coding.
    # Per-turn response_format would rewrite that prefix and strip fenced replies.
    return [message('system',
        'For incident bundle extraction, return one compact JSON object only. '
        'Start with { and end with }. No explanation, Markdown, code fences or tool calls. '
        'For separate file-read and programming requests follow the requested format instead.')]


def _turn(f, turn, history):
    facts = _facts()
    target = GROWTH[turn]
    records = [
        ('--- FILE: services/worker_0.yaml ---\nworker_pool:\n  node_id: node-0\n'
         f'  retry_backoff_ms: -50  # CRITICAL CONFIG BUG: {facts[0]["bug_code"]} (causes tight spin loop)\n'
         '  max_connections: 128\n--- END FILE ---'),
        f'Primary service region: {facts[1]["region"]}. Configuration: retry_increment=11.',
        ('2026-12-04T16:00:44Z INFO audit.verify node=node-0 checkpoint=deep_archive '
         f'verification_token={facts[2]["audit_token"]} integrity=verified'),
        f'FINAL CONFIG UPDATE: retry_increment={RETRY_INCREMENT} supersedes all earlier values. '
        f'Release label: {facts[3]["release"]}.',
    ]
    marks = [((.15, .41, .78, .93)[turn], '\n'+records[turn]+'\n')]
    if turn < 3:
        for i in range(2*turn, 2*turn+2):
            marks.append((.25+.4*(i%2), '\nRule card: '+RULES[i]+'\n'))
    else:
        marks.extend((.1+.14*i, '\nAuthoritative correction: '+rule+'\n') for i, rule in enumerate(CORRECTIONS))
    expected = facts[turn] if turn < 3 else {k: v for group in facts for k, v in group.items()}
    ask = ('\nEnd of bundle. Extract the following fields '
           + ('from this turn: ' if turn < 3 else 'from all turns, using the latest values only: ')
           + ', '.join(expected) + '. Use JSON integers for numeric settings and exact strings otherwise. '
           + ('Use the repository-relative file path and misconfigured field name. ' if 'bug_code' in expected else '')
           + 'Reply with just the JSON object on one line. No tools, analysis or Markdown. First character: {')
    base = f.measure(_body([*history, _user('x')], 192, tools=True))[1]-1
    text = f.bundle(target-base, _salt(f'grow{turn}')+'\n# Production Incident Bundle — Service Node 0\n',
                    sorted(marks), ask)
    return _user(text), expected


def _verify_growth(turns):
    need(tuple(row['target'] for row in turns) == GROWTH, 'skipped or reordered growing turn')
    need(all(_answer(row['content'], expected) for row, expected in zip(turns, (*_facts()[:3],
             {k: v for group in _facts() for k, v in group.items()}))), 'incorrect growing recall')


class _RejectedAnswer(Invalid):
    """The stream completed but the model failed its output contract."""


class _Panel:
    def __init__(self, chat, f):
        self.chat, self.f = chat, f
        self.samples, self.metrics, self.holdouts = [], {}, {}
        self.fingerprints = {}
        self.passed_cases = 0
        self.ids = set()

    def measure(self, name, req, *, target=None, warm=0, grant=None, probe=False, history_ids=(), timed=False):
        warmup = name is None
        name = name or 'warmup'
        _check_ids(req['messages'], list(history_ids))
        key, expected = self.f.measure(req)
        budget = req['max_tokens']
        need(expected+budget <= CONTEXT, 'fixture exceeds context')
        if target is not None:
            need(abs(expected-target) <= 128, 'fixture size drift: '+name)
        row = self.chat(req)
        n, out, cached = native_counts(row['usage'], row['timings'])
        need(row['model'] in MODELS and (n, out, cached) ==
             (row['prompt_tokens'], row['completion_tokens'], row['cached_tokens']), 'invalid chat record')
        need(abs(n-expected) <= 128 and (target is None or abs(n-target) <= 128)
             and n+budget <= CONTEXT and out <= budget, 'native budget mismatch: '+name)
        if warm is not None:
            if warm:
                need(cached >= warm, 'missing warm reuse: '+name)
            else:
                need(cached == 0, 'unexpected prompt reuse: '+name)
        details = row['usage'].get('completion_tokens_details', {})
        need(not row['reasoning'] and isinstance(details, dict) and details.get('reasoning_tokens', 0) == 0
             and not re.search(r'</?(?:think|tool_call)>', row['content'], re.I), 'reasoning or tool markup leak')
        if grant:
            accepted = _grant(row, grant) and row['call_id'] not in self.ids
            if accepted:
                self.ids.add(row['call_id'])
        else:
            accepted = ((row['finish'] == 'stop' or ((probe or timed) and row['finish'] == 'length' and out == budget))
                        and not row['call_id'] and not row['tool_name'] and not row['tool_args']
                        and row['content'].strip())
        if warmup:
            need(accepted, 'truncated or unexpected warmup')
            return row
        need(name not in self.fingerprints, 'duplicate workload')
        raw = {k: row[k] for k in ('content', 'reasoning', 'tool_name', 'tool_args', 'finish')}
        self.fingerprints[name] = {k: digest(v) for k, v in raw.items()}
        sample = {k: row[k] for k in ('model', 'prompt_tokens', 'completion_tokens', 'cached_tokens',
                                      'usage', 'timings', 'finish', 'ttft_s', 'visible_ttft_s', 'wall_s',
                                      'decode_s', 'wall_decode_tps', 'wall_prefill_tps')}
        sample.update(name=name, target=target, expected_prompt_tokens=expected, budget=budget,
                      prompt_sha256=key, cache='warm' if cached else 'cold')
        self.samples.append(sample)
        if not accepted:
            reason = 'invalid tool grant' if grant else 'truncated or unexpected answer'
            self.score(False, {'reason': reason})
            raise _RejectedAnswer(reason+': '+name)
        return row

    def score(self, ok, semantic=None):
        sample = self.samples[-1]
        sample['correct'] = ok
        if semantic is not None:
            sample['semantic'] = semantic
        self.fingerprints[sample['name']]['semantic'] = digest([ok, semantic])

    def metric(self, key, field):
        value = self.samples[-1][field]
        need(_positive(value), 'missing metric: '+key)
        self.metrics.setdefault(key, []).append(value)

    def warmup(self):
        row = self.measure(None, _short_request('warmup', CODE))
        need(_sustained(row, 'code'), 'unusable code warmup')

    def short(self):
        for task in panel.TASKS:
            row = self.measure('short-'+task[0], _body([_user(panel.LANG+task[2])], panel.CAP))
            self.coding(row, task)
        row = self.measure('short-read', _body(panel.TOOL_MESSAGES, panel.CAP, tools=True), grant='policy.txt')
        self.score(True, {'grant': 'policy.txt'})
        msgs = [*panel.TOOL_MESSAGES, *_tool_pair(row, panel.POLICY)]
        # The tool reply extends the live slot. Its cache count is evidence, not a cold speed sample.
        cont = self.measure('short-price', _body(msgs, panel.CAP, tools=True), warm=None,
                            history_ids=[row['call_id']])
        self.coding(cont, panel.POLICY_TASK)
        for i in range(6):
            for kind, task in (('code', CODE), ('prose', PROSE)):
                name = f'{kind}-{i}'
                row = self.measure(name, _short_request(name, task), timed=True)
                # Retain diagnostic throughput for capped replies, but never qualify one.
                self.score(row['finish'] == 'stop' and _sustained(row, kind))
                self.metric(kind+'_decode_tps', 'wall_decode_tps')
                self.metric(kind+'_ttft_s', 'ttft_s')

    def coding(self, row, task):
        ok, detail = panel.code_score(row['content'], task)
        self.passed_cases += detail.get('passed', 0)
        self.score(ok, detail)

    def needle(self, size, index=0):
        name = f'cold-{size}-{index}'
        req, answer = self.f.needle(size, name)
        row = self.measure(name, req, target=size)
        self.score(_answer(row['content'], answer))
        self.metric(f'cold_{size//1000}k_ttft_s', 'ttft_s')

    def cached(self):
        # Periodic snapshots occur at chunk ends, not at every nominal 16K interval.
        # Keep a complete 32K chunk in common before the sibling user messages diverge.
        target = 32768 + 1024
        key = _salt('cached-value')
        sys_msg = message('system', self.f.bundle(target-48, _salt('cached-system')+'\nArchive.\n',
                          [(.4, f'\nCurrent verification key: {key}\n')], '\nEnd of archive.'))
        for i in range(7):
            name = 'prefix-seed' if not i else f'prefix-sibling-{i}'
            msgs = [sys_msg, _user(_salt(name)+'\nReturn only the current verification key.')]
            row = self.measure(name, _body(msgs, 64, checkpoint=True, reuse=True),
                               target=target, warm=16384 if i else 0)
            self.score(_answer(row['content'], key))
            if i:
                self.metric('cached_ttft_s', 'ttft_s')
        # Negative control: no cached state for this fresh system, and both opt-outs explicit.
        msgs = [message('system', _salt('opt-out')+'\n'+sys_msg['content']), msgs[-1]]
        row = self.measure('prefix-opt-out', _body(msgs, 64), target=target)
        self.score(_answer(row['content'], key))

    def warm_needle(self):
        req, answer = self.f.needle(128000, 'warm-needle', checkpoint=True)
        seed = self.measure('warm-seed', req, target=128000)
        self.score(_answer(seed['content'], answer))
        msgs = [*req['messages'], message('assistant', seed['content']), _user('Repeat the keys in reverse order only.')]
        row = self.measure('warm-needle', _body(msgs, 128, reuse=True), warm=110000)
        self.score(_answer(row['content'], ' '.join(reversed(answer.split()))))

    def tune_long(self):
        # Separate from the release holdouts: no rule cards or hidden cases in this screen.
        req = self.f.code(240000, 'tune-seed', checkpoint=True)
        seed = self.measure('tune-seed', req, target=240000)
        self.score(_sustained(seed, 'code'))
        for i in range(6):
            msgs = [*req['messages'], message('assistant', seed['content']),
                    _user(_salt(f'tune-{i}')+'\nImplement a second version. '+CODE)]
            row = self.measure(f'tune-{i}', _body(msgs, 320, reuse=True), warm=220000)
            self.score(_sustained(row, 'code'))
            self.metric('continuation_240k_wall_s', 'wall_s')

    def grow(self):
        history, turns, ids = _growth_history(), [], []
        for i, size in enumerate(GROWTH):
            user, expected = _turn(self.f, i, history)
            history.append(user)
            row = self.measure(f'grow-{size}', _body(list(history), 192, tools=True, checkpoint=True, reuse=i>0),
                               target=size, warm=GROWTH[i-1]-18000 if i else 0, history_ids=ids)
            reply = _archive_reply(row['content'], expected)
            self.score(reply is not None)
            if reply is None:
                return
            history.append(message('assistant', reply))
            turns.append(dict(target=size, content=row['content']))
            if i == 1:
                history.append(_user('Read retry.txt using read_file, path exactly retry.txt. Then respond with '
                                     'only the exact rollout label from the file.'))
                call = self.measure('grow-read', _body(list(history), 128, tools=True, checkpoint=True, reuse=True),
                                    warm=62000, grant='retry.txt')
                self.score(True, {'grant': 'retry.txt'})
                ids = [call['call_id']]
                label = _salt('rollout')
                history.extend(_tool_pair(call, f'Rollout label: {label}\nInitial retry wait = 37 ms. '
                                               'Use the latest retry_increment from service configuration for backoff.'))
                row = self.measure('grow-tool', _body(list(history), 64, tools=True, checkpoint=True, reuse=True),
                                   warm=62000, history_ids=ids)
                self.score(_answer(row['content'], label))
                history.append(message('assistant', row['content']))
        _verify_growth(turns)
        retry = ('retry_wait', ('attempt',), '', [(x,) for x in (-8, -1, 0, 1, 5, 23, 24, 25, 30, 500)],
                 lambda a: min(500, 37+max(0, a)*RETRY_INCREMENT))
        ask = (panel.LANG+'Implement retry_wait(attempt) in milliseconds. Do not call tools again. '
               'Use the initial retry wait in the earlier retry.txt tool result '
               'plus the latest configured retry_increment for each attempt. Treat negative attempts as zero. '
               'Cap at 500 milliseconds.')
        body = _body([*history, _user(ask)], panel.CAP, tools=True, reuse=True)
        row = self.measure('grow-implementation', body, warm=220000, history_ids=ids)
        self.score(*panel.code_score(row['content'], retry))
        for name, task in self.f.holdouts.items():
            body = _body([*history, _user(_challenge(task))], self.f.budgets[name], tools=True, reuse=True)
            row = self.measure('holdout-'+name, body, warm=220000, history_ids=ids)
            ok, detail = grade_holdout(row['content'], task)
            self.score(ok, detail)
            self.metric('continuation_240k_wall_s', 'wall_s')
            self.metric('continuation_240k_ttft_s', 'ttft_s')
            sustained = row['completion_tokens'] >= 256
            self.holdouts[name] = dict(solved=ok, wall_s=row['wall_s'], sustained=sustained,
                                       completion_tokens=row['completion_tokens'], decode_tps=row['wall_decode_tps'])
            if sustained:
                self.metric('continuation_240k_decode_tps', 'wall_decode_tps')

    def probe(self):
        # Observe rather than cancel at 30 s: drain to native usage and [DONE]. Count only text visible
        # by that deadline using the very same tokenizer, not server chunks or a rate extrapolation.
        req = _body([_user(_salt('probe')+'\nWrite a detailed Python standard library programming handbook. '
                           'Cover 100 different modules with distinct worked examples, pitfalls and tests. '
                           'Continue for as long as possible without repetition.')], 16384)
        row = self.measure('decode-probe', req, probe=True)
        self.score(True)
        self.samples[-1].update(early_stop=row['decode_s'] < 30, hit_cap=row['finish'] == 'length',
                                visible_tokens_30s=len(self.f.tok.encode(row['content'][:row['chars_30']])),
                                observed_s=min(30, row['decode_s']))

    def result(self, full):
        solved = [h['wall_s'] for h in self.holdouts.values() if h['solved']]
        failures = [s['name'] for s in self.samples if not s['correct'] and not s['name'].startswith('holdout-')]
        code = median(self.metrics['code_decode_tps'])
        if code < 150:
            failures.append('short code below 150 tok/s')
        if self.passed_cases != 164:
            failures.append('short coding gate')
        if full and len(self.holdouts) != 6:
            failures.append('incomplete holdout')
        summary = dict(correct=not failures, passed_cases=self.passed_cases, total_cases=164,
                       solved=len(solved), failures=failures,
                       median_verified_wall_s=median(solved) if solved else None,
                       sustained_count=len(self.metrics.get('continuation_240k_decode_tps', [])),
                       **{k: median(v) for k, v in self.metrics.items()})
        return dict(full=full, valid=not failures, fixtures_sha256=self.f.digest, samples=self.samples,
                    summary=summary, fingerprints=self.fingerprints, holdouts=self.holdouts, metrics=self.metrics)


def run_panel(chat, fixtures, *, full, primary='code_decode_tps'):
    need(primary in PRIMARY, 'unknown primary')
    p = _Panel(chat, fixtures)
    p.warmup()
    p.short()
    p.needle(4096)
    p.needle(32768)
    p.cached()
    if not p.result(False)['valid']:
        return p.result(full)
    if full:
        p.needle(65536)
    if full or primary == 'cold_128k_ttft_s':
        for i in range(6):
            p.needle(128000, i)
    if full:
        p.needle(250000)
        p.needle(260096)
        p.warm_needle()
        try:
            p.grow()
        except _RejectedAnswer:
            # Never extend a failed conversation. The independent probe and
            # subsequent arms still run; transport and evidence failures abort.
            pass
        p.probe()
    elif primary == 'continuation_240k_wall_s':
        p.tune_long()
    return p.result(full)


def run_profile(chat, fixtures, *, targets=(32768, 128000, 240000)):
    p = _Panel(chat, fixtures)
    p.warmup()
    for target in targets:
        name = f'profile-{target}'
        row = p.measure(name, fixtures.code(target, name), target=target)
        p.score(_sustained(row, 'code'))
        p.samples[-1]['fingerprints'] = p.fingerprints[name]
    return p.samples


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _bootstrap(ratios):
    rng = random.Random(panel.SEED)
    estimates = sorted(median(rng.choices(ratios, k=len(ratios))) for _ in range(10000))
    return [estimates[249], estimates[9749]]


def _metric(name, arrays):
    sign = -1 if name.endswith('_s') else 1
    medians = [median(a) for a in arrays]
    x, y, z = [v**sign for v in medians]
    best = max(x, z)
    ratio = y/best
    spread = best/min(x, z)
    return dict(medians=medians, n=len(arrays[0]), worst_gain=ratio-1, noise=spread-1,
                above_noise=ratio > max(1.01, spread), secondary_ok=y >= .97*best)


def _usable(arm):
    metrics = arm.get('metrics', {})
    free = arm.get('gpu_free_min_mib')
    return (arm.get('valid') is True and arm.get('safety_ok') is True and _positive(free) and free >= 1536
            and _positive(arm.get('startup_s')) and arm.get('summary', {}).get('passed_cases') == 164
            and arm.get('fixtures_sha256') and arm.get('fingerprints') and arm.get('samples')
            and all(isinstance(a, list) and a and all(map(_positive, a)) for a in metrics.values())
            and len(metrics.get('code_decode_tps', [])) >= 6 and median(metrics['code_decode_tps']) >= 150
            and len(metrics.get('prose_decode_tps', [])) >= 6 and len(metrics.get('cached_ttft_s', [])) >= 6
            and 'cold_4k_ttft_s' in metrics and 'cold_32k_ttft_s' in metrics
            and (not arm.get('full') or (set(arm.get('holdouts', {})) == set(_holdouts())
                 and len(metrics.get('cold_128k_ttft_s', [])) >= 6
                 and len(metrics.get('continuation_240k_wall_s', [])) >= 6)))


def decide(left, candidate, right, *, primary, lossless):
    """Bracket a challenger. The coordinator must supply independent safety and launch receipts."""
    reasons, metrics = [], {}
    result = dict(valid=False, passed=False, primary=primary, metrics=metrics, parity=False,
                  paired_losses=[], quality_gain=False, repeat_required=False, reasons=reasons)
    arms = (left, candidate, right)
    if primary not in PRIMARY:
        reasons.append('unknown primary')
    for role, arm in zip(('left control', 'candidate', 'right control'), arms):
        if not _usable(arm):
            reasons.append('invalid '+role)
    if reasons:
        return result

    def pairing(arm):
        return (arm['full'], arm['fixtures_sha256'], set(arm['metrics'])-{'continuation_240k_decode_tps'},
                [(s['name'], s['cache'], s['budget'], s['prompt_sha256']) for s in arm['samples']])

    if not pairing(left) == pairing(candidate) == pairing(right):
        reasons.append('unpaired workload or cache regime')
        return result
    for name in sorted(left['metrics'].keys()-{'continuation_240k_decode_tps'}):
        arrays = [arm['metrics'][name] for arm in arms]
        if len(set(map(len, arrays))) != 1:
            reasons.append('unpaired scores: '+name)
            return result
        metrics[name] = _metric(name, arrays)
    if primary not in metrics or metrics[primary]['n'] < 6:
        reasons.append('insufficient paired primary samples')
        return result
    metrics['startup_s'] = _metric('startup_s', [[a['startup_s']] for a in arms])
    result['parity'] = left['fingerprints'] == candidate['fingerprints'] == right['fingerprints']
    result['valid'] = True
    if lossless and not result['parity']:
        reasons.append('greedy divergence')
    if left['full']:
        sets = [{k for k, h in a['holdouts'].items() if h['solved']} for a in arms]
        losses = (sets[0] | sets[2]) - sets[1]
        result['paired_losses'] = sorted(losses)
        if losses:
            reasons.append('paired holdout loss')
        result['quality_gain'] = not losses and len(sets[1]) > max(len(sets[0]), len(sets[2]))
        shared = sorted(set.intersection(*sets))
        if shared:
            arrays = [[a['holdouts'][k]['wall_s'] for k in shared] for a in arms]
            metrics['verified_wall_s'] = _metric('verified_wall_s', arrays)
        sustained = [name for name in shared if all(arm['holdouts'][name].get('sustained') for arm in arms)]
        if sustained:
            arrays = [[a['holdouts'][k]['decode_tps'] for k in sustained] for a in arms]
            metrics['continuation_240k_decode_tps'] = _metric('continuation_240k_decode_tps', arrays)
        result['solved'] = list(map(len, sets))
        result['ranking'] = sorted(range(3), key=lambda i: (
            -len(sets[i]), arms[i]['summary']['median_verified_wall_s'] or math.inf,
            -arms[i]['gpu_free_min_mib']))
        if primary == 'continuation_240k_wall_s' and not result['quality_gain'] and len(shared) < 6:
            reasons.append('insufficient paired verified completions')
    for key, metric in metrics.items():
        if not metric['secondary_ok']:
            reasons.append('regression: '+key)
    gain = metrics[primary]
    sign = -1 if primary.endswith('_s') else 1
    scores = [a['metrics'][primary] for a in arms]
    ratios = [b**sign/max(a**sign, c**sign) for a, b, c in zip(*scores)]
    gain['paired_ci95'] = _bootstrap(ratios)
    if not result['quality_gain']:
        if not gain['above_noise']:
            reasons.append('gain within control noise')
        if gain['paired_ci95'][0] <= 1:
            reasons.append('paired interval includes no improvement')
    result['passed'] = not reasons
    result['repeat_required'] = result['passed'] and gain['worst_gain'] >= .10
    return result
