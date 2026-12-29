"""Conditional repeat economics from the four released arena starts."""
from fractions import Fraction
from math import isfinite
from pathlib import Path

from deep256_arena_score import ORDER, _parity, rows
from deep256_panel import need

_BATCHES = (1, 4, 16, 64, 256)
_CONTROLS = ('A1', 'A2')
_CANDIDATES = ('B1', 'B2')
_TOKENS = dict(input='n', output='out', cached='cached', reasoning='thought')
_DRAFTS = ('offered', 'accepted', 'suffix_offered', 'writer_offered', 'writer_accepted', 'writer_suffix_offered')
_SUFFIX = ('suffix_offered', 'writer_suffix_offered')
_PLACEMENT = ('expert_slots', 'backing_bytes', 'backing_bytes_rounded', 'backing', 'fully_pinned',
              'prefill_share', 'pcie_refinement_observed', 'matched', 'hits', 'lookups', 'offloaded')
_RESOURCES = ('samples', 'gpu_free_mib', 'available_bytes', 'peak_bytes')


def _summary(saved, audit):
    groups = dict(warm=(saved['warm'],), writers=saved['cases'], tool=(saved['tool'],))
    native = audit['native']
    return dict(verified_per_batch=sum(row['verified'] for row in saved['cases']),
                tokens={phase: {kind: sum(row[key] for row in group) for kind, key in _TOKENS.items()}
                        for phase, group in groups.items()},
                draft_exposure={key: native[key] for key in _DRAFTS},
                placement={key: native[key] for key in _PLACEMENT},
                resources={key: audit['resources'][key] for key in _RESOURCES})


def _delta(control, candidate):
    return {key: candidate[key] - control[key] for key in control}


def _seconds(value):
    need(type(value) in (float, int) and isfinite(value) and value > 0, 'invalid arena phase duration')
    # Compare recorded decimal durations, not rounded rates or float sums at a crossing.
    return Fraction(str(value))


def _phases(saved, audit):
    startup = _seconds(audit['startup_s'])
    warm = _seconds(saved['warm']['reply_s'])
    panel = _seconds(saved['wall_s'])
    tool = _seconds(saved['tool_s'])
    need(tool < panel, 'terminal interval leaves no writer wall')
    return dict(startup_s=startup, warm_reply_s=warm, writer_wall_s=panel-tool, terminal_tool_s=tool,
                once_s=startup+warm, repeat_s=panel)


def _project(control, candidate, solves):
    cold_extra = candidate['once_s'] - control['once_s']
    recurring_savings = control['repeat_s'] - candidate['repeat_s']
    # Strictly cheaper when n * recurring_savings > cold_extra. A cheaper
    # first batch need not imply cheaper later batches when the slope is worse.
    if recurring_savings > cold_extra:
        first = 1
    elif recurring_savings > 0:
        first = cold_extra // recurring_savings + 1
    else:
        first = None

    batches = []
    for repeats in _BATCHES:
        left = control['once_s'] + repeats*control['repeat_s']
        right = candidate['once_s'] + repeats*candidate['repeat_s']
        delta = right - left
        verified = repeats*solves
        batches.append(dict(repeats=repeats, verified=verified, control_s=float(left), candidate_s=float(right),
                            candidate_minus_control_s=float(delta), candidate_cheaper=delta < 0,
                            control_verified_per_hour=float(3600*verified/left),
                            candidate_verified_per_hour=float(3600*verified/right)))
    return dict(first_strictly_cheaper_repeat=first, batches=batches,
                screen=cold_extra < 4*recurring_savings)


def _compare(arms, audits, *, timed):
    """Use only a complete, authenticated bracket; never access unapproved durations."""
    labels = set(ORDER)
    need(arms.keys() == audits.keys() == labels and type(timed) is bool, 'incomplete arena bracket')
    emitted = {label: rows(arms[label]) for label in ORDER}
    summaries = {label: _summary(arms[label], audits[label]) for label in ORDER}
    phases = {}
    crossings = {}
    for candidate in _CANDIDATES:
        crossings[candidate] = {}
        for control in _CONTROLS:
            a, b = summaries[control], summaries[candidate]
            parity = _parity(emitted[control], emitted[candidate])
            draft_delta = _delta(a['draft_exposure'], b['draft_exposure'])
            exposure_matched = parity['draft_changes'] == 0 and not any(draft_delta[key] for key in _SUFFIX)
            reasons = []
            if not timed:
                reasons.append('source timing not authorized')
            if not parity['matched']:
                reasons.append('request, answer, grade or work parity failed')
            if not exposure_matched:
                reasons.append('draft exposure changed')
            solves = a['verified_per_batch']
            if not solves:
                reasons.append('no verified solves for the shared denominator')
            result = dict(parity=parity, exposure_matched=exposure_matched, timed=not reasons, screen=False,
                          reasons=reasons, candidate_minus_control=dict(
                              tokens={phase: _delta(a['tokens'][phase], b['tokens'][phase]) for phase in a['tokens']},
                              draft_exposure=draft_delta,
                              placement={key: b['placement'][key] - a['placement'][key]
                                         for key in ('expert_slots', 'backing_bytes', 'hits', 'lookups', 'offloaded')},
                              resources=_delta(a['resources'], b['resources'])))
            crossings[candidate][control] = result
            if reasons:
                continue
            for label in (control, candidate):
                if label not in phases:
                    phases[label] = _phases(arms[label], audits[label])
            result.update(_project(phases[control], phases[candidate], solves))

    for label, costs in phases.items():
        summaries[label]['phases'] = {key: float(value) for key, value in costs.items()}
    return dict(arms=summaries, crossings=crossings, timing_authorized=timed,
                timed=all(result['timed'] for group in crossings.values() for result in group.values()),
                screen=all(result['screen'] for group in crossings.values() for result in group.values()),
                projection=dict(once=['startup', 'warm reply'], per_batch=['mixed 22-writer wall', 'terminal tool'],
                                excluded=['teardown and recovery', 'time outside measured phases'],
                                assumes='unchanged panel costs and verified outcomes on the same worker'))


def study(source: Path) -> dict:
    from deep256_dual_inputs import arena

    arms, audits, timed, evidence = arena(source)
    return dict(_compare(arms, audits, timed=timed), evidence_sha256=evidence)
