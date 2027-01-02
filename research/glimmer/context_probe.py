"""Private two-turn Glimmer retrieval on independent llama.cpp slots."""

import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from random import Random
from threading import Barrier
from time import perf_counter


_NAMES = (
    ('cedar', 'kite', 'lagoon', 'quartz', 'willow', 'orchid'),
    ('birch', 'finch', 'harbor', 'agate', 'alder', 'dahlia'),
    ('fir', 'lark', 'delta', 'onyx', 'maple', 'lily'),
    ('pine', 'wren', 'bay', 'amber', 'spruce', 'poppy'),
)
_DEPTHS = (5, 14, 45, 54, 84, 94)
# Neither question asks for its values in document order.
_FIRST = (2, 5, 0)
_FOLLOW = (4, 1, 3)
_CAP = 40
# The model otherwise inserts the server's wall date on each template call.
# Keep the original synthetic snapshot date through midnight and across reruns.
_SNAPSHOT_DATE = '2027-01-01'


@dataclass
class _Lane:
    id_slot: int
    seed: int
    rows: int
    values: list[str]
    offsets: list[int]
    prompt: str
    ids: list[int]


def _record(i, seed):
    area = ('billing', 'search', 'auth', 'alerts', 'archive', 'orders', 'inventory')[(i + seed) % 7]
    limit = 100 + (i * 37 + seed) % 900
    tag = f'{i:05d}'
    match i % 4:
        case 0:
            return f'src/{area}/{tag}.py: def ready(job): return job.size < {limit}\n'
        case 1:
            return f'test/{area}/{tag}.ts: expect(retry({limit})).toBe(false);\n'
        case 2:
            return f'config/{area}/{tag}.toml: timeout_ms = {limit}\n'
        case _:
            return f'docs/{area}/{tag}.md: Flush the queue after {limit} writes.\n'


def _question(slot, order):
    names = ', '.join(_NAMES[slot][i] for i in order)
    return f'Release IDs for {names}? Only the three numbers in that order, separated by spaces.'


def _tokens(post, text, *, special=False):
    ids = post('/tokenize', dict(content=text, add_special=special, parse_special=True))['tokens']
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError('invalid tokenization')
    return ids


def _render(post, text, *, previous=None):
    messages = [dict(role='system', content='Answer from the supplied repository snapshot.'),
                dict(role='user', content=text)]
    prompt = post('/apply-template', dict(messages=messages, reasoning_effort='low',
                                          chat_template_kwargs={'current_date': _SNAPSHOT_DATE}))['prompt']
    user = prompt.find('<|start|>user<|message|>')
    if user < 0 or prompt.find(text, user) < 0 or not prompt.endswith('<|start|>assistant'):
        raise ValueError('unexpected Glimmer generation prompt')
    # Glimmer 1.5 defaults to xhigh (512) if the effort binding is lost.
    system = prompt[:user]
    if system.count('Current date:') != 1 or f'Current date: {_SNAPSHOT_DATE}.' not in system:
        raise ValueError('Glimmer snapshot date not rendered')
    if system.count('Reasoning strength:') != 1 or 'Reasoning strength: 8.' not in system:
        raise ValueError('Glimmer low reasoning effort not rendered')
    # Prefill the final-answer channel. The native /completion route does not
    # parse ATEM. b13559 drops assistant end_turn on the Glimmer template path,
    # so retain the exact previous transcript and explicitly end the user reply.
    if previous is not None:
        initial, answer = previous
        if not initial.startswith(system):
            raise ValueError('follow-up changed the system prompt')
        return ''.join((initial, answer, '<|eot|>', prompt[user:], ' to=user<|message|>'))
    return prompt + ' to=user<|message|>'


def _fixture(post, window, seed, slot, facts):
    target = window * 95 // 100
    sample = ''.join(_record(i, seed) for i in range(64))
    sample_n = len(_tokens(post, sample))
    if sample_n < 64:
        raise ValueError('invalid repository token density')
    count = round(target * 64 / sample_n)
    for _ in range(5):
        if not 6 <= count <= window:
            break
        rows = [_record(i, seed) for i in range(count)]
        for depth, fact in reversed(list(zip(_DEPTHS, facts, strict=True))):
            rows.insert(count * depth // 100, f'config/releases.toml:{fact}\n')
        text = 'Repository snapshot:\n' + ''.join(rows) + _question(slot, _FIRST)
        prompt = _render(post, text)
        ids = _tokens(post, prompt, special=True)
        error = target - len(ids)
        if abs(error) <= window // 125:
            return prompt, ids, count
        count += round(error * 64 / sample_n)
    raise ValueError('could not calibrate repository to requested window')


def _position(post, ids, fact, depth):
    # Locate the whole key/value span in the submitted IDs, not a byte offset
    # or the nominal fraction of rows. Leading space belongs to the BPE word.
    marker = _tokens(post, fact)
    found = None
    start = 0
    while True:
        try:
            pos = ids.index(marker[0], start)
        except ValueError:
            break
        if ids[pos:pos + len(marker)] == marker:
            if found is not None:
                raise ValueError('ambiguous retrieval fact')
            found = pos
        start = pos + 1
    if found is None or abs(100 * found / len(ids) - depth) > 7:
        raise ValueError('missing or misplaced retrieval fact')
    return found


def _prepare(post, window, seed, slot, used):
    rng = Random((seed << 32) | window)
    names = _NAMES[slot]
    values = []
    # Even if the other lanes' IDs occur in this sample, six fresh IDs remain.
    for n in rng.sample(range(10000000, 100000000), len(names) + len(used)):
        if n not in used:
            used.add(n)
            values.append(str(n))
            if len(values) == len(names):
                break
    facts = [f' {key} = {value}' for key, value in zip(names, values, strict=True)]
    prompt, ids, count = _fixture(post, window, seed, slot, facts)
    offsets = [_position(post, ids, fact, d) for fact, d in zip(facts, _DEPTHS, strict=True)]
    return _Lane(slot, seed, count + len(facts), values, offsets, prompt, ids)


def _request(lane, window, cache):
    if len(lane.ids) + _CAP > window:
        raise ValueError('prompt and completion budget exceed window')
    return dict(prompt=lane.ids, id_slot=lane.id_slot, cache_prompt=cache,
                temperature=0, seed=lane.seed, n_predict=_CAP, stream=False, response_fields=[
                    'id_slot', 'content', 'stop', 'stop_type', 'truncated',
                    'tokens_evaluated', 'tokens_predicted', 'timings',
                ])


def _grade(lane, order, reply, wall, max_reuse):
    timing = reply['timings']
    cached, processed, predicted = (timing[k] for k in ('cache_n', 'prompt_n', 'predicted_n'))
    if (reply['stop'] is not True or type(reply['id_slot']) is not int or reply['id_slot'] != lane.id_slot
            or type(reply['truncated']) is not bool
            or reply['stop_type'] not in ('eos', 'limit', 'word')):
        raise ValueError('invalid completion termination or slot')
    if (any(type(n) is not int for n in (cached, processed, predicted,
                                         reply['tokens_evaluated'], reply['tokens_predicted']))
            or not 0 <= cached <= max_reuse or processed <= 0
            or cached + processed != len(lane.ids) or reply['tokens_evaluated'] != len(lane.ids)
            or predicted != reply['tokens_predicted'] or not 1 <= predicted <= _CAP):
        raise ValueError('inconsistent prompt, reuse or completion counts')
    ttft = timing['prompt_ms']
    if type(ttft) not in (int, float) or not math.isfinite(ttft) or ttft <= 0:
        raise ValueError('invalid server prompt time')
    expected = [lane.values[i] for i in order]
    answer = reply['content']
    words = answer.split()
    if reply['truncated']:
        grade = 'context_truncated'
    elif reply['stop_type'] != 'eos':
        grade = 'nonterminal'
    elif words != expected:
        grade = 'wrong_answer'
    else:
        grade = 'solved'
    return answer, dict(
        prompt_sha256=hashlib.sha256(lane.prompt.encode()).hexdigest(),
        answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
        fact_start_tokens=[lane.offsets[i] for i in order],
        prompt_tokens=len(lane.ids), processed_tokens=processed, reused_tokens=cached,
        completion_tokens=predicted, wall_s=wall, server_ttft_ms=ttft,
        stop_type=reply['stop_type'], truncated=reply['truncated'], grade=grade,
        exact_by_position=[i < len(words) and words[i] == value for i, value in enumerate(expected)],
    )


def _wave(post, window, lanes, previous=None):
    # Finish all preparation and budget checks before *any* slot starts waiting.
    requests = [_request(lane, window, previous is not None) for lane in lanes]
    gate = Barrier(len(lanes)) if len(lanes) > 1 else None

    def send(body):
        if gate is not None:
            gate.wait(timeout=30)
        start = perf_counter()
        reply = post('/completion', body)
        return reply, start, perf_counter()

    if gate is None:
        responses = [send(requests[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            try:
                responses = list(pool.map(send, requests))
            finally:
                gate.abort()  # Also release waiters if thread submission failed.

    turns = []
    for lane, (reply, start, end) in zip(lanes, responses, strict=True):
        max_reuse = 0
        if previous is not None:
            _, first = previous[lane.id_slot]
            max_reuse = first['prompt_tokens'] + first['completion_tokens']
        order = _FIRST if previous is None else _FOLLOW
        turns.append(_grade(lane, order, reply, end - start, max_reuse))

    # Intersect client POST intervals, not proof of overlapping server execution.
    starts = [start for _, start, _ in responses]
    ends = [end for _, _, end in responses]
    overlap = max(0.0, min(ends) - max(starts)) if len(lanes) > 1 else 0.0
    return turns, max(ends) - min(starts), dict(all_clients_s=overlap, start_skew_s=max(starts) - min(starts))


def _probe(post, slots, window, seed):
    if type(slots) is not int or slots not in (1, 2, 4):
        raise ValueError('expected 1, 2 or 4 slots')
    if type(window) is not int or not 4096 <= window <= 262144:
        raise ValueError('expected a window from 4096 to 262144 tokens')
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError('expected a fixed llama.cpp seed')
    used = set()
    lanes = [_prepare(post, window, (seed + slot) % (2**32 - 1), slot, used) for slot in range(slots)]
    firsts, first_wall, first_overlap = _wave(post, window, lanes)
    for lane, (answer, _) in zip(lanes, firsts, strict=True):
        prompt = _render(post, _question(lane.id_slot, _FOLLOW), previous=(lane.prompt, answer))
        ids = _tokens(post, prompt, special=True)
        if len(ids) <= len(lane.ids) or any(a != b for a, b in zip(lane.ids, ids)):
            raise ValueError('follow-up lost original token prefix')
        lane.prompt, lane.ids = prompt, ids

    follows, follow_wall, follow_overlap = _wave(post, window, lanes, firsts)
    reports = []
    for lane, (answer, first), (_, follow) in zip(lanes, firsts, follows, strict=True):
        if any(lane.values[i] in answer for i in _FOLLOW):
            follow['grade'] = 'leaked_by_first_turn'
        reports.append(dict(window=window, seed=lane.seed, repository_rows=lane.rows,
                            completion_budget=_CAP, retrieval=first, follow_up=follow,
                            solved=first['grade'] == follow['grade'] == 'solved'))
    return reports, [first_wall, follow_wall], [first_overlap, follow_overlap]


def run_context(post, *, window, seed=173) -> dict:
    """Return sanitized retrieval evidence. TTFT uses server prompt time, not HTTP streaming."""
    reports, _, _ = _probe(post, 1, window, seed)
    return reports[0]


def run_lanes(post, *, slots, window, seed=173) -> dict:
    """Qualify two synchronized waves; each slot must reuse ≥99% of its original prompt."""
    reports, walls, overlaps = _probe(post, slots, window, seed)
    for slot, report in enumerate(reports):
        reused = report['follow_up']['reused_tokens']
        reuse_ok = 100 * reused >= 99 * report['retrieval']['prompt_tokens']
        report.update(id_slot=slot, reuse_ok=reuse_ok, solved=report['solved'] and reuse_ok)
    return dict(solved=all(row['solved'] for row in reports), lanes=reports,
                wave_wall_s=walls, wall_s=sum(walls), wave_client_overlap=overlaps)
