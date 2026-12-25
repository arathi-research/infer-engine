"""Offline A1/B/A2 prefix screen. A pass is not a qualification decision."""
import math
import re
import sys

import deep256_panel as p


_SIBLINGS = tuple(f'prefix-sibling-{i}' for i in range(1, 7))
_COLD = ('prefix-seed', 'prefix-opt-out')
_NAMES = (_COLD[0], *_SIBLINGS, _COLD[1], 'branch-a', 'branch-b', 'resume-a', 'changed-repo')
_ANSWERS = {'content', 'reasoning', 'tool_name', 'tool_args', 'finish', 'semantic'}
_SHA256 = re.compile('[0-9a-f]{64}')


def _hash(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _positive(value):
    return type(value) in (int, float) and 0 < value <= sys.float_info.max


def _validate(rows, fingerprints):
    p.need(isinstance(fingerprints, dict) and fingerprints.keys() == rows.keys(), 'incomplete fingerprints')
    for name, row in rows.items():
        answer = fingerprints[name]
        p.need(isinstance(answer, dict) and answer.keys() == _ANSWERS and all(map(_hash, answer.values())),
               'invalid answer fingerprint')
        p.need(_hash(row.get('prompt_sha256')), 'invalid prompt fingerprint')
        prompt = p._count(row, 'prompt_tokens', 1)
        budget = p._count(row, 'budget', 1)
        p.need(prompt + budget <= p.CONTEXT and p._count(row, 'completion_tokens', 1) <= budget
               and p._count(row, 'cached_tokens') <= prompt, 'inconsistent token counts')
        p.need(_positive(row.get('ttft_s')) and _positive(row.get('wall_s'))
               and row['ttft_s'] <= row['wall_s'], 'invalid sample timing')
        p.need(row.get('correct') is True, 'incorrect or ungraded sample')


def _compare(values, label, reasons):
    left, trial, right = values
    if left != right:
        reasons.append('controls divergent: ' + label)
    if trial != left and trial != right:
        reasons.append('candidate divergent: ' + label)


def _repairs(arms, metrics, reasons):
    identities, solved, rates = [], [], []
    for arm in arms:
        repairs = arm.get('repairs')
        summary = repairs.get('summary') if isinstance(repairs, dict) else None
        if not isinstance(summary, dict):
            reasons.append('missing repair evidence')
            return
        signature = repairs.get('signature')
        count, tasks, rate = (summary.get(k) for k in ('solved', 'tasks', 'verified_per_hour'))
        if not (isinstance(signature, str) and signature.strip() and type(tasks) is int and tasks == 16
                and type(count) is int and 0 <= count <= tasks and type(rate) in (int, float)
                and (rate == 0 if count == 0 else _positive(rate))):
            reasons.append('invalid repair evidence')
            return
        identities.append((signature, count))
        solved.append(count)
        rates.append(rate)
    metrics.update(solved=solved, verified_per_hour=rates)
    _compare(identities, 'repair drift', reasons)
    if min(solved) < 6:
        reasons.append('fewer than six verified repairs')


def _reuse(batches, metrics, reasons):
    if any(rows[name].get('cached_tokens') != 0 for rows in batches for name in _COLD):
        reasons.append('seed or opt-out not cold')
    counts = [[rows[name].get('cached_tokens') for name in _SIBLINGS] for rows in batches]
    if not all(type(n) is int and 0 <= n <= p.CONTEXT for arm in counts for n in arm):
        reasons.append('invalid sibling cache evidence')
        return
    # Same native warm floor as _Panel.cached; a hit alone is not incremental reuse.
    if min(map(min, counts)) < 16384:
        reasons.append('insufficient warm sibling reuse')
    extra = [b - max(a, c) for a, b, c in zip(*counts)]
    metrics.update(sibling_cached_tokens=counts, extra_cached_tokens=extra)
    if min(extra) <= 0:
        reasons.append('no incremental reuse over both controls on every sibling')


def _resume(batches, metrics, reasons):
    resume = [rows['resume-a'].get('ttft_s') for rows in batches]
    if not all(map(_positive, resume)):
        return  # Invalid sample already recorded.
    ratio = resume[1] / min(resume[0], resume[2])
    if not _positive(ratio):
        reasons.append('invalid resume comparison')
        return
    metrics['resume_ttft_s'] = dict(n=1, medians=resume, slowdown=ratio-1, screening_only=True)
    # Bound elapsed time directly, not the percentage loss in its reciprocal.
    if ratio > 1.03:
        reasons.append('resume-a TTFT regression over 3%')


def _timings(batches, metrics, reasons):
    times = [[rows[name].get('ttft_s') for name in _SIBLINGS] for rows in batches]
    if not all(_positive(t) for arm in times for t in arm):
        return  # Invalid sample already recorded; never drop a pair.
    try:
        gain = p._metric('cached_ttft_s', times)
        ratios = [min(a, c) / b for a, b, c in zip(*times)]
        p.need(all(map(_positive, ratios)) and all(map(_positive, gain['medians']))
               and math.isfinite(gain['worst_gain']) and math.isfinite(gain['noise']), 'invalid ratio')
        gain['paired_ci95'] = p._bootstrap(ratios)
        p.need(all(map(_positive, gain['paired_ci95'])), 'invalid interval')
    except (ArithmeticError, p.Invalid):
        reasons.append('invalid cached TTFT comparison')
        return
    metrics['cached_ttft_s'] = gain
    if not gain['above_noise']:
        reasons.append('cached TTFT gain within drift or 1% floor')
    if gain['paired_ci95'][0] <= 1:
        reasons.append('paired interval includes no improvement')


def probes(arms):
    """Validate the common probes independently from the lever being compared."""
    reasons, batches = [], []
    for role, arm in zip(('A1', 'B', 'A2'), arms, strict=True):
        if arm.get('safety_ok') is not True:
            reasons.append('unsafe: ' + role)
        samples = arm.get('samples')
        if not isinstance(samples, list) or not all(isinstance(s, dict) for s in samples):
            reasons.append('invalid samples: ' + role)
            continue
        if tuple(s.get('name') for s in samples) != _NAMES:
            reasons.append('incomplete or reordered workload: ' + role)
        rows = {s['name']: s for s in samples if s.get('name') in _NAMES}
        if len(rows) != len(samples):  # Duplicate or unknown names cannot be paired reliably.
            continue
        batches.append(rows)
        try:
            _validate(rows, arm.get('fingerprints'))
        except p.Invalid as exc:
            reasons.append(role + ': ' + str(exc))

    if len(batches) == 3:
        fields = ('prompt_sha256', 'budget', 'prompt_tokens', 'completion_tokens')
        _compare([[rows[name].get(k) for name in _NAMES if name in rows for k in fields] for rows in batches],
                 'workload or token counts', reasons)
        _compare([arm.get('fingerprints') for arm in arms], 'answer fingerprints', reasons)
    return batches, reasons


def decide(left, trial, right):
    """Return only fixed diagnostics and numeric evidence, ordered A1/B/A2."""
    arms = [arm if isinstance(arm, dict) else {} for arm in (left, trial, right)]
    batches, reasons = probes(arms)
    metrics = {}
    _repairs(arms, metrics, reasons)
    if len(batches) == 3:
        if all('resume-a' in rows for rows in batches):
            _resume(batches, metrics, reasons)
        if all(name in rows for rows in batches for name in _SIBLINGS):
            _timings(batches, metrics, reasons)
            if all(name in rows for rows in batches for name in _COLD):
                _reuse(batches, metrics, reasons)
    return dict(passed=not reasons, screening_only=True, reasons=reasons, metrics=metrics)
