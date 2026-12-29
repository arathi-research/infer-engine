"""Bind both stock observations to each real writer, without issuing requests."""
from hashlib import sha256

import deep256_campaign as campaign
import deep256_campaign_prefix as prefix
import deep256_lazy_boundary as boundary
import deep256_panel as p
import deep256_prefix_repairs as workload
import deep256_prefix_tail as tail


_ARMS = ('A1', 'A2')


def _requests(history, task):
    direct = campaign.off(task.prompt)
    full = workload._body(history, task.prompt, workload._CAP)
    brief, fence, private = task.prompt.partition('\n```\n')
    contract, marker, broken = brief.partition('\nBroken function:\n```python\n')
    snapshot = history[1]['content']
    p.need(contract and marker and broken.strip() and fence and private.strip()
           and brief + fence in snapshot and private.strip() not in snapshot
           and direct['messages'] == [full['messages'][-1]] == [p._user(task.prompt)],
           'incomplete contract or private snapshot content')
    p.need(all(body['max_tokens'] == 768 and body['seed'] == 173 and body['temperature'] == 0
               and 'strata_prefix' not in body for body in (direct, full))
           and direct['cache_prompt'] is direct['strata_checkpoint'] is False,
           'writer settings drift')
    return direct, full


def _repository(bundle, fixtures, group, tasks, start):
    history = workload._history(tasks)
    rows = {arm: bundle['full'][arm][group]['rows'] for arm in _ARMS}
    p.need(all(len(batch) == len(tasks) for batch in rows.values()), 'incomplete repository')
    cuts = []
    direct_tokens = full_tokens = 0
    for i, task in enumerate(tasks):
        direct, full = _requests(history, task)
        key, n = fixtures.measure(direct)
        request = p.digest(direct)
        binding = bundle['direct_plan']['cases'][1 + start + i]  # After warm-up.
        p.need(binding == dict(name=task.name, render=key, n=n, cap=direct['max_tokens'], request=request),
               'direct manifest drift')

        # Keep the ids from this exact render instead of tokenizing a second time for the cuts.
        text = fixtures.render(full)
        digest = sha256(text.encode()).hexdigest()
        ids = fixtures.tok.encode(text, parse_special=True)
        p.need(0 < n <= p.CONTEXT - 768 and 0 < len(ids) <= p.CONTEXT - 768, 'writer outside context')
        for arm in _ARMS:
            case = bundle['direct'][arm]['cases'][start + i]
            row = rows[arm][i]
            writer = row['calls'][0]
            p.need(case['name'] == row['name'] == task.name and case['request'] == request
                   and case['prompt'] == key and case['n'] == n and writer['role'] == 'writer'
                   and writer['prompt'] == digest and writer['n'] == len(ids) and writer['cap'] == 768,
                   'writer receipt drift')

        pinned = dict(full, strata_prefix={'messages': 2})
        declared = prefix._pin_tokens(fixtures, pinned, ids)
        legacy = prefix._pin_tokens(fixtures, tail.reserve_tail(pinned), ids)
        if not cuts:
            # Even a shared assistant acknowledgement is outside the public declaration.
            messages, tools, kwargs = fixtures.frontend.openai_to_messages(full)
            kwargs['add_generation_prompt'] = False
            public = fixtures.template.render(messages[:2], tools=tools, **kwargs)
            p.need(declared <= prefix._lcp(ids, fixtures.tok.encode(public, parse_special=True)),
                   'cut exceeds public snapshot')
        cuts.append((ids, declared, legacy))
        direct_tokens += n
        full_tokens += len(ids)
    return dict(writers=len(tasks), full_tokens=full_tokens, direct_tokens=direct_tokens,
                **boundary.analyze(cuts))


def render(bundle):
    tasks = campaign.tasks()
    p.need(len(tasks) == len({task.name for task in tasks}) == 22
           and len(bundle['direct_plan']['cases']) == 25
           and all(len(bundle['direct'][arm]['cases']) == 22 for arm in _ARMS)
           and bundle['prefix_plan']['tail_chars'] == tail.TAIL_CHARS == 512, 'writer roster or tail drift')
    fixtures = p.fixtures()
    return dict(repairs=_repository(bundle, fixtures, 'repairs', tasks[:16], 0),
                transfer=_repository(bundle, fixtures, 'transfer', tasks[16:], 16))
