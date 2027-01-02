"""Independent Chat Completions workers: grade code and measure actual streaming overlap."""

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from threading import Barrier
from time import monotonic

from panel import _case


@dataclass
class Reply:
    message: dict
    events: list[float]
    started: float
    ended: float
    summary: dict


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError('invalid usage')
    return value


def consume(response, started, expected_model, *, clock=monotonic):
    """Record arrival of nonempty text/reasoning chunks, not headers or heartbeats."""
    if response.status != 200 or response.getheader('Content-Type', '').split(';')[0] != 'text/event-stream':
        raise ValueError(f'not a chat stream: HTTP {response.status}')
    finish = usage = timings = None
    events, reasoning, text = [], [], []
    first_answer = None
    for raw in response:
        if not raw.strip() or raw.startswith(b':'):
            continue
        if not raw.startswith(b'data:'):
            raise ValueError('non-data event')
        data = raw[5:].strip()
        if data == b'[DONE]':
            break
        frame = json.loads(data)
        if 'error' in frame or frame.get('model') != expected_model:
            raise ValueError('wrong serving identity or error event')
        if frame.get('usage') is not None:
            if usage is not None and usage != frame['usage']:
                raise ValueError('inconsistent usage')
            usage = frame['usage']
        if 'timings' in frame:
            timings = frame['timings']
        if not frame['choices']:
            continue
        choice, = frame['choices']
        if finish is not None or choice.get('index') != 0:
            raise ValueError('unexpected choice after completion or wrong choice')
        delta = choice['delta']
        if delta.get('tool_calls') or delta.get('function_call'):
            raise ValueError('unexpected tool call')
        thought, content = delta.get('reasoning_content') or '', delta.get('content') or ''
        if thought or content:
            events.append(clock())
            if thought:
                reasoning.append(thought)
            if content:
                if first_answer is None:
                    first_answer = events[-1]
                text.append(content)
        finish = choice.get('finish_reason')
    else:
        raise ValueError('unterminated stream')
    ended = clock()
    if not usage or not events or not finish:
        raise ValueError('empty stream or missing final accounting')
    prompt, output = (_count(usage[key]) for key in ('prompt_tokens', 'completion_tokens'))
    if not prompt or not output or usage['total_tokens'] != prompt + output or prompt + output > 262144:
        raise ValueError('invalid window accounting')
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if timings and 'cache_n' in timings:
        if cached is not None and cached != timings['cache_n']:
            raise ValueError('inconsistent cache accounting')
        cached = timings['cache_n']
    if cached is not None and _count(cached) > prompt:
        raise ValueError('reuse exceeds supplied prompt')
    visible = ''.join(text)
    summary = dict(model=expected_model, finish=finish, prompt_tokens=prompt, cached_tokens=cached,
                   completion_tokens=output, chunks=len(events), reasoning_chunks=len(reasoning),
                   first_s=events[0] - started, wall_s=ended - started,
                   answer_s=None if first_answer is None else first_answer - started,
                   answer_sha256=hashlib.sha256(visible.encode()).hexdigest())
    if timings:
        summary['server'] = {k: timings[k] for k in ('prompt_n', 'predicted_n', 'prompt_per_second',
                             'predicted_per_second', 'draft_n', 'draft_n_accepted') if k in timings}
    return Reply(dict(role='assistant', content=visible, reasoning_content=''.join(reasoning)),
                 events, started, ended, summary)


def overlap(replies):
    """Require both streams to advance *inside* their shared nonempty-delta interval."""
    a, b = replies
    left = max(a.events[0], b.events[0])
    right = min(a.events[-1], b.events[-1])
    counts = [sum(left < t < right for t in reply.events) for reply in replies]
    return dict(wall_s=max(a.ended, b.ended) - min(a.started, b.started),
                delta_overlap_s=max(0., right - left), interior_chunks=counts,
                concurrent=right - left >= .1 and min(counts) >= 2)


def wave(calls):
    gate = Barrier(2)

    def send(call):
        gate.wait(10)
        return call()

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(send, calls))


def coding(model, lane, seed=237):
    """One schema edit and one new function; never execute generated code."""
    cases = [_case(seed, turn, lane) for turn in (0, 1)]
    instructions = ['Return only a Python module containing these two functions in order. '
                    'Use exactly the specified names, statements and expressions. No prose or tests.']
    expected = []
    for case in cases:
        instructions += [case.prompt.partition('Complete the indented function body')[0], case.signature]
        expected.append(case.signature + '\n' + case.answer)
    body = dict(model=model, messages=[dict(role='user', content='\n'.join(instructions))],
                temperature=0, seed=seed, max_tokens=1536, cache_prompt=False, reasoning_effort='high')
    return body, '\n\n'.join(expected)


def code_ok(reply, expected):
    if reply.summary['finish'] != 'stop':
        return False
    answer = reply.message['content'].strip()
    if answer.startswith(('```python\n', '```py\n', '```\n')) and answer.endswith('\n```'):
        answer = answer.partition('\n')[2][:-4]
    try:
        return ast.dump(ast.parse(answer)) == ast.dump(ast.parse(expected))
    except (SyntaxError, ValueError, RecursionError):
        return False
