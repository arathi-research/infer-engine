"""One single-slot Nano screen. Only the repair sandbox may run generated code."""
import math
import secrets
import time

import deep256_panel as deep
import deep256_repairs as repairs

MODEL = 'nano61'
CONTEXT = 131072
MIN_RECALL = 128000
CHAT = '/v1/chat/completions'
# The checker allows 40 s plus 15 s to stop its cgroup and 5 s to reap it.
CHECK_SECONDS = 60


class _Stop(Exception):
    """Local admission failures only. Host safety and transport errors propagate."""


def _body(prompt, limit, **options):
    # Nano's embedded template supports low/high/max, not enable_thinking=False.
    return dict(model=MODEL, messages=[deep.message('user', prompt)], seed=deep.panel.SEED,
                temperature=0, max_tokens=limit, stream=False, cache_prompt=False,
                reasoning_effort='low', **options)


def _recall(send):
    def count(text, special):
        tokens = send('/tokenize', dict(content=text, add_special=special, parse_special=True)).get('tokens')
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise _Stop('invalid tokenization')
        return len(tokens)

    needle = secrets.token_hex(8)
    prefix = f'Archive header. The Tern verification tag is {needle}.\n'
    block = 'Measurement complete; no changes were requested by the operator.\n'
    tail = '\nEnd of archive. Return only the exact Tern verification tag from the archive header.'
    target = MIN_RECALL + 512
    copies = round(target * 64 / count(block * 64, False))
    # Size the actual templated request before committing the slot to a long prefill.
    for _ in range(3):
        if not 0 < copies * len(block) <= 2**20:
            break
        body = _body(prefix + block * copies + tail, 128)
        rendered = send('/apply-template', body).get('prompt')
        if not isinstance(rendered, str) or needle not in rendered or tail.strip() not in rendered:
            raise _Stop('invalid recall template')
        n = count(rendered, True)
        if MIN_RECALL <= n <= CONTEXT - body['max_tokens']:
            return body, needle, n
        copies = round(copies * target / n)
    raise _Stop('recall outside slot bounds')


def _tool_ok(message, finish):
    calls = message.get('tool_calls')
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return False
    call = calls[0]
    fn = call.get('function')
    if call.get('type') != 'function' or not isinstance(fn, dict):
        return False
    row = dict(tool_name=fn.get('name'), tool_args=fn.get('arguments'), call_id=call.get('id'),
               finish=finish, content=message.get('content') if message.get('content') is not None else '')
    if not all(isinstance(v, str) for v in row.values()):
        return False
    try:
        return deep._grant(row, 'policy.txt')
    except deep.Invalid:  # malformed or duplicate JSON keys
        return False


def _measure(row, response, *, context=CONTEXT):
    # Never copy untrusted response objects, diagnostic strings or token sequences into the receipt.
    timings = response.get('timings')
    if isinstance(timings, dict):
        row['timings'] = {k: timings[k] for k in ('cache_n', 'prompt_n', 'predicted_n', 'draft_n', 'draft_n_accepted')
                          if type(timings.get(k)) is int and timings[k] >= 0}
        for k in ('prompt_ms', 'predicted_ms', 'prompt_per_second', 'predicted_per_second'):
            v = timings.get(k)
            if type(v) in (float, int) and 0 <= v < math.inf:
                row['timings'][k] = v
    usage = response.get('usage')
    counts = row['usage'] = {k: deep._count(usage, k, 1) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    for key, detail in (('prompt_tokens_details', 'cached_tokens'), ('completion_tokens_details', 'reasoning_tokens')):
        if isinstance(usage.get(key), dict) and detail in usage[key]:
            counts[detail] = deep._count(usage[key], detail)
    prompt, completion = counts['prompt_tokens'], counts['completion_tokens']
    deep.need(prompt + completion == counts['total_tokens'] and completion <= row['max_tokens']
              and prompt + row['max_tokens'] <= context, 'inconsistent usage')
    if isinstance(timings, dict) and {'cache_n', 'prompt_n', 'predicted_n'} <= timings.keys():
        deep.native_counts(usage, timings)


def _grade(row, response, task, expected, *, model=MODEL, context=CONTEXT, expanded=False,
           min_recall=MIN_RECALL):
    _measure(row, response, context=context)
    deep.need(response.get('model') == model, 'wrong model')
    choices = response.get('choices')
    deep.need(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict), 'invalid choices')
    choice = choices[0]
    message = choice.get('message')
    deep.need(isinstance(message, dict) and message.get('role') == 'assistant'
              and message.get('function_call') is None, 'invalid assistant message')
    finish = choice.get('finish_reason')
    row['finish'] = finish if finish in ('stop', 'length', 'tool_calls', 'content_filter') else 'other'
    reasoning = message.get('reasoning_content') or message.get('reasoning')
    row['reasoning_chars'] = len(reasoning) if isinstance(reasoning, str) else 0
    if row['kind'] == 'tool':
        deep.need(_tool_ok(message, finish), 'incorrect tool call')
    else:
        deep.need(finish == 'stop', 'incomplete answer')
        content = message.get('content')
        deep.need(isinstance(content, str) and message.get('tool_calls') in (None, []), 'invalid text answer')
        if task is not None:
            result = repairs.grade(task, content, expanded=expanded)
            deep.need(result['ok'], result['reason'])
        else:
            if row['kind'] == 'recall':
                deep.need(row['usage']['prompt_tokens'] >= min_recall, 'short recall prompt')
                if min_recall >= 260000:
                    deep.need(context == 262144, 'invalid recall context')
                    timings = response.get('timings')
                    deep.need(isinstance(timings, dict), 'missing native counts')
                    _, _, cached = deep.native_counts(response.get('usage'), timings)
                    deep.need(cached == 0, 'cached recall prompt')
                    deep.need(content == expected, 'answer mismatch')
            deep.need(content.strip() == expected, 'answer mismatch')
    row['ok'] = True


def run(post, budget, *, on_case=None):
    """Return sanitized receipts and optionally emit each as graded, before the next request.

    The budget excludes the host's recovery window.
    """
    started = time.monotonic()
    tasks = repairs.tasks()
    deep.need(len(tasks) == 8, 'standard repair set changed')
    rows = []
    report = dict(model=MODEL, context=CONTEXT, seed=deep.panel.SEED, temperature=0, reasoning_effort='low',
                  cases=rows, complete=False, repairs_total=len(tasks))

    def send(path, body, *, reserve=0, minimum=0):
        remaining = budget() - reserve - 2
        if remaining <= minimum:
            raise _Stop('insufficient time')
        return post(path, body, remaining)

    def case(kind, body, *, task=None, expected=None, prompt_tokens=None):
        row = dict(kind=kind, name=task.name if task else kind, max_tokens=body['max_tokens'], ok=False)
        if prompt_tokens is not None:
            row['templated_prompt_tokens'] = prompt_tokens
        start = time.monotonic()
        response = send(CHAT, body, reserve=CHECK_SECONDS if task else 0, minimum=120 if kind == 'recall' else 0)
        received = time.monotonic()
        row['wall_s'] = received - start
        rows.append(row)
        if task and budget() <= CHECK_SECONDS:
            row['reason'] = 'insufficient grading time'
            raise _Stop(row['reason'])
        try:
            _grade(row, response, task, expected)
        except deep.Invalid as exc:
            row['reason'] = str(exc)
        row['grade_s'] = time.monotonic() - received
        if on_case is not None:
            on_case(row)

    try:
        case('warmup', _body('Reply with exactly OK.', 32), expected='OK')
        for task in tasks:
            case('repair', _body(task.prompt, 768), task=task)
        case('tool', _body('Call read_file exactly once with path policy.txt. Return only the tool call.', 192,
                           tools=[deep.panel.TOOL], parallel_tool_calls=False))
        if budget() <= 122:
            raise _Stop('insufficient time')
        body, needle, n = _recall(send)
        case('recall', body, expected=needle, prompt_tokens=n)
        report['complete'] = True
    except _Stop as exc:
        report['stop'] = str(exc)
    report['repairs_passed'] = sum(row['ok'] for row in rows if row['kind'] == 'repair')
    report['ok'] = report['complete'] and all(row['ok'] for row in rows)
    report['wall_s'] = time.monotonic() - started
    return report
