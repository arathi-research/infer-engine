"""Private two-turn repository fixtures calibrated on each mixed worker's chat template."""

from collections.abc import Callable
from dataclasses import dataclass
from random import Random

from context_probe import (_DEPTHS, _FIRST, _FOLLOW, _NAMES, _SNAPSHOT_DATE,
                           _position, _question, _record, _tokens)


_WINDOW = 262144
_OUTPUT = 2048


def _render(post, body, lane):
    prompt = post('/apply-template', body)['prompt']
    user, generation = (('<|start|>user<|message|>', '<|start|>assistant') if lane == 0 else
                        ('<|im_start|>user\n', '<|im_start|>assistant\n<think>'))
    start = prompt.find(user)
    if start < 0 or not prompt.rstrip().endswith(generation):
        raise ValueError('unexpected generation prompt')
    header = prompt[:start]
    if lane == 0:
        if header.count('Current date:') != 1 or f'Current date: {_SNAPSHOT_DATE}.' not in header:
            raise ValueError('Glimmer snapshot date not rendered')
        if header.count('Reasoning strength:') != 1 or 'Reasoning strength: 256.' not in header:
            raise ValueError('Glimmer high effort not rendered')
    elif header.count('Reasoning effort is set to ') != 1 or 'Reasoning effort is set to high.' not in header:
        raise ValueError('Qwen4 high effort not rendered')
    messages = body['messages']
    snapshot = messages[1]['content']
    start += len(user)
    if not prompt.startswith(snapshot, start):
        raise ValueError('missing repository snapshot')
    if len(messages) > 2:
        tail = prompt[start + len(snapshot):]
        question = tail.find(user + messages[-1]['content'])
        if question < 0 or messages[2]['content'].strip() not in tail[:question]:
            raise ValueError('missing assistant history or follow-up')
    return header, _tokens(post, prompt, special=True)


@dataclass(repr=False)
class _Fixture:
    request: dict
    tokens: int
    expected: tuple[str, ...]
    next_expected: tuple[str, ...]
    _post: Callable
    _lane: int
    _header: str

    def follow(self, message):
        """Replay the actual assistant message, never a corrected or prefabricated answer."""
        content = message.get('content')
        reasoning = message.get('reasoning_content') or message.get('reasoning') or ''
        if (message.get('role') != 'assistant' or not isinstance(content, str) or not content.strip()
                or not isinstance(reasoning, str) or message.get('tool_calls')):
            raise ValueError('expected a completed assistant reply')
        if any(value in content or value in reasoning for value in self.next_expected):
            raise ValueError('first turn leaked a follow-up ID')
        assistant = dict(role='assistant', content=content)
        if reasoning:
            assistant['reasoning_content'] = reasoning
        question = dict(role='user', content=_question(self._lane, _FOLLOW))
        body = dict(self.request, messages=[*self.request['messages'], assistant, question])
        header, ids = _render(self._post, body, self._lane)
        if header != self._header:
            raise ValueError('follow-up changed the system prompt')
        if len(ids) <= self.tokens or len(ids) + _OUTPUT > _WINDOW:
            raise ValueError('follow-up outside context budget')
        return body


def prepare(post, model, lane, target, seed=237):
    """Build an exact-size chat prompt. Only /apply-template and /tokenize are called."""
    if type(lane) is not int or lane not in (0, 1):
        raise ValueError('expected lane 0 (Glimmer) or 1 (Qwen4)')
    if type(target) is not int or not 4096 <= target <= _WINDOW - 2 * _OUTPUT - 128:
        raise ValueError('target must leave room for both completions and the follow-up')
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError('expected a fixed llama.cpp seed')

    # Separate numeric ranges keep independently prepared lanes disjoint, even across seeds.
    low = 10000000 + lane * 45000000
    rng = Random((seed << 32) | target)
    values = tuple(map(str, rng.sample(range(low, low + 45000000), len(_DEPTHS))))
    facts = [f' {key} = {value}' for key, value in zip(_NAMES[lane], values, strict=True)]
    options = (dict(current_date=_SNAPSHOT_DATE) if lane == 0 else
               dict(enable_thinking=True, reasoning_effort='high'))
    system = dict(role='system', content='Answer from the supplied repository snapshot.')
    sample = ''.join(_record(i, seed + lane) for i in range(64))
    density = len(_tokens(post, sample)) / 64
    if density < 1:
        raise ValueError('invalid repository token density')
    count, pad = round(target / density), 0
    for _ in range(5):
        if not len(facts) <= count <= target:
            break
        rows = [_record(i, seed + lane) for i in range(count)]
        for depth, fact in reversed(list(zip(_DEPTHS, facts, strict=True))):
            rows.insert(count * depth // 100, f'config/releases.toml:{fact}\n')
        # Alternating letters and digits give single-token increments on both BPEs.
        rows.append('docs/build.md: revision b0' + ('a1' * 32)[:pad] + '\n')
        text = 'Repository snapshot:\n' + ''.join(rows) + _question(lane, _FIRST)
        body = dict(model=model, messages=[system, dict(role='user', content=text)],
                    reasoning_effort='high', chat_template_kwargs=options, temperature=0,
                    seed=seed, max_tokens=_OUTPUT, cache_prompt=True, stream=False)
        header, ids = _render(post, body, lane)
        error = target - len(ids)
        if not error:
            for fact, depth in zip(facts, _DEPTHS, strict=True):
                _position(post, ids, fact, depth)
            return _Fixture(body, len(ids), tuple(values[i] for i in _FIRST),
                            tuple(values[i] for i in _FOLLOW), post, lane, header)
        if 0 <= pad + error <= 64:
            pad += error
        else:
            count += round((pad + error - 32) / density)
            pad = 0
    raise ValueError('could not calibrate repository to requested token count')
