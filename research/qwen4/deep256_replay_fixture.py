#!/usr/bin/env python3
"""Bind the epoch 28 branch-B input offline, without retaining a prompt or token file."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import deep256_panel as panel
import deep256_prefix as prefix
from deep256_panel import digest, need

PLAN_SHA256 = 'c9d885873375f1a7b695d5fee303a82126c27ab7b2b5c87b58431bf924d36fbf'
SPLIT = 20017
TOTAL = 20050
SUFFIX = 33
VOCAB = 248320

_Encoded = tuple[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True, repr=False)
class ReplayFixture:
    """Private B input. ID hashes use the panel's compact JSON array encoding."""
    render: str
    ids: tuple[int, ...]
    split: int
    render_sha256: str
    ids_sha256: str
    prefix_sha256: str
    suffix_sha256: str
    fixture_sha256: str


def _plan(text: str, expected: str) -> dict:
    plan = panel._json(text)
    # Epoch 28 used run_deep256.digest, not the compact panel encoding.
    actual = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    need(actual == expected, 'epoch 28 plan drift')
    return plan


def _bind(branches: dict, a: _Encoded, b: _Encoded, head: _Encoded) -> ReplayFixture:
    system, shared = head
    need(len(shared) == SPLIT and all(type(i) is int for i in shared), 'wrong system message boundary')
    for name, (text, tokens) in (('branch-a', a), ('branch-b', b)):
        sha = hashlib.sha256(text.encode()).hexdigest()
        need([sha, len(tokens)] == branches[name], 'frozen branch render or count drift')
        need(text.startswith(system) and len(tokens) > SPLIT and
             all(x == y for x, y in zip(shared, tokens)), 'nonshared system prefix')
        need(all(type(i) is int and 0 <= i < VOCAB for i in tokens), 'invalid native token')

    render, ids = b
    need(len(ids) == TOTAL and len(ids) - SPLIT == SUFFIX, 'wrong branch-B extent')
    # The message cut is not the longest common prefix. Both user turns start
    # alike, and A is longer; require different content, not just extra IDs.
    need(any(a[1][i] != ids[i] for i in range(SPLIT, min(len(a[1]), TOTAL))), 'indistinct private tails')
    render_sha = branches['branch-b'][0]
    ids_sha, prefix_sha, suffix_sha = digest(ids), digest(shared), digest(ids[SPLIT:])
    identity = digest(dict(plan=PLAN_SHA256, render=render_sha, ids=ids_sha, split=SPLIT,
                           prefix=prefix_sha, suffix=suffix_sha))
    return ReplayFixture(render, ids, SPLIT, render_sha, ids_sha, prefix_sha, suffix_sha, identity)


def plan_path() -> Path:
    value = os.environ.get('DEEP256_REPLAY_PLAN')
    if not value:
        raise SystemExit('DEEP256_REPLAY_PLAN must name the historical replay plan')
    return Path(value)


def load_fixture() -> ReplayFixture:
    """Regenerate both requests, verify the pinned system cut, and return B only."""
    plan = _plan(plan_path().read_text(encoding='utf-8'), PLAN_SHA256)
    source = Path(prefix.__file__)
    need(hashlib.sha256(source.read_bytes()).hexdigest() == plan['sources'][source.name], 'branch source drift')
    fixtures = panel.fixtures()
    need(fixtures.digest == plan['fixtures'], 'render or tokenizer assets drift')
    bodies = {name: body for name, body, _ in prefix.branches(fixtures) if name in ('branch-a', 'branch-b')}
    a, b = bodies['branch-a'], bodies['branch-b']
    need(a['messages'][0] == b['messages'][0] and b['messages'][0]['role'] == 'system', 'system message drift')

    def encode(text: str) -> _Encoded:
        return text, tuple(fixtures.tok.encode(text, parse_special=True))

    # Re-render the pinned first message alone, without the assistant prompt.
    # Never tokenize a detached tail: replay uses slices of the full B encoding.
    messages, tools, kwargs = fixtures.frontend.openai_to_messages(b)
    system = fixtures.template.render(messages[:1], tools=tools, add_generation_prompt=False, **kwargs)
    return _bind(plan['branches'], encode(fixtures.render(a)), encode(fixtures.render(b)), encode(system))


if __name__ == '__main__':
    try:
        fixture = load_fixture()
    except (panel.Invalid, OSError, ImportError, ValueError, LookupError):
        raise SystemExit('replay fixture unavailable or rejected') from None
    print(json.dumps(dict(prefix_tokens=fixture.split, prompt_tokens=len(fixture.ids),
                          suffix_tokens=len(fixture.ids) - fixture.split), sort_keys=True))
