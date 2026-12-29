"""Simultaneously ready #89 short jobs, replayed serially at fixed verdict costs.

Only completion latency can change. The duration oracle bounds mean completion,
not time to a verified fix, and is never a scheduling input or a screen.
"""
from fractions import Fraction
from pathlib import Path

import deep256_campaign as campaign
import deep256_cta_panel as cta
import deep256_lazy_sources as sources
from deep256_panel import _json, need

_ARMS = ('A1', 'A2')
_GROUPS = {'original': slice(0, 16), 'transfer': slice(16, 22)}


def _seconds(value):
    return Fraction(str(value))


def _shortest_first(lengths):
    # Stable ties retain manifest order. No observed replies or grades are available here.
    return sorted(range(len(lengths)), key=lengths.__getitem__)


def _completion(order, costs, rows, start):
    elapsed, total, first = start, 0, None
    rank = (95*len(order) + 99)//100
    for position, i in enumerate(order, 1):
        elapsed += costs[i]
        total += elapsed
        if position == rank:  # Completions are already ordered, including failed jobs.
            p95 = elapsed
        if first is None and rows[i]['verified']:
            first = elapsed
    return dict(mean_s=total/len(order), p95_s=p95, first_verified_s=first, wall_s=elapsed)


def _wave(rows, costs, prompt_order, start):
    fcfs = _completion(range(len(rows)), costs, rows, start)
    prompt = _completion(prompt_order, costs, rows, start)
    oracle = _completion(_shortest_first(costs), costs, rows, start)
    need(fcfs['wall_s'] == prompt['wall_s'] == oracle['wall_s'], 'changed wave wall')
    passes = (10*prompt['mean_s'] <= 9*fcfs['mean_s'] and 100*prompt['p95_s'] <= 103*fcfs['p95_s']
              and prompt['first_verified_s'] is not None and prompt['first_verified_s'] <= fcfs['first_verified_s'])

    def report(metrics):
        return {key: None if value is None else float(value) for key, value in metrics.items()}

    return dict(jobs=len(rows), verified=sum(r['verified'] for r in rows), start_s=float(start),
                fcfs=report(fcfs), prompt=report(prompt), oracle=report(oracle),
                mean_reduction=float(1 - prompt['mean_s']/fcfs['mean_s']),
                p95_change=float(prompt['p95_s']/fcfs['p95_s'] - 1),
                mean_regret_s=float(prompt['mean_s'] - oracle['mean_s']), screen=passes)


def _arm(panel, orders):
    rows = panel['cases']
    costs = [_seconds(r['verdict_s']) for r in rows]
    # Charge all unassigned short time up front in EACH standalone wave. The
    # validator allows a microsecond of clock rounding, never a negative charge.
    start = max(0, _seconds(panel['wall_s']) - _seconds(panel['tool_s']) - sum(costs))
    return {name: _wave(rows[group], costs[group], orders[name], start) for name, group in _GROUPS.items()}


def study(source: Path) -> dict:
    plan = _json(sources._read(source/'plan.json', 'direct_plan'))
    need(plan['issue'] == 89 and plan['track'] == 'cta-engine', 'wrong wave source plan')
    roster = campaign.tasks()
    manifest, long_manifest = plan['cases'], plan['spec']['long_manifest']
    cta._manifests(manifest, long_manifest, roster)
    # Freeze both feasible schedules before reading either arm's observations.
    lengths = [binding['n'] for binding in manifest[1:23]]
    orders = {name: _shortest_first(lengths[group]) for name, group in _GROUPS.items()}
    panels = {}
    for arm in _ARMS:
        panel = _json(sources._read(source/'comparison'/arm/'panel.json', 'direct_'+arm))
        cta._validate(panel, manifest, long_manifest, roster)
        panels[arm] = panel
    arms = {arm: _arm(panel, orders) for arm, panel in panels.items()}
    hashes = {key: sources._SHA256[key] for key in ('direct_plan', 'direct_A1', 'direct_A2')}
    return dict(arms=arms, source_sha256=hashes,
                screen=all(group['screen'] for arm in arms.values() for group in arm.values()))
