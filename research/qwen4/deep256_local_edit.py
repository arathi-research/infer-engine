"""One localized retry against the public broken function, never the reference."""
import random

import deep256_panel as p
import deep256_prefix_audit as audit
import deep256_prefix_gate as gate
import deep256_prefix_repairs as workload
import deep256_productivity as prod
import deep256_retry as retry
import deep256_retry_stats as stats


SEARCH = '<<<<<<< SEARCH'
DIVIDER = '======='
REPLACE = '>>>>>>> REPLACE'
INSTRUCTIONS = f'''Repair the ORIGINAL broken function above, not the failed submission. Trace the contract against the original code and isolate the smallest faulty expression or statement. Keep the signature, helpers and all unrelated lines unchanged. No imports, I/O, extra functions or input mutation.
Return exactly ONE edit, without Markdown fences or explanation, in this format:
{SEARCH}
exact original line(s), including indentation
{DIVIDER}
corrected line(s), including indentation
{REPLACE}
The search lines must occur exactly once in the original. Copy them literally. Include adjacent context only if necessary to make the match unique.'''


def apply_edit(source, reply):
    """Match complete lines, including indentation. Never execute generated text here."""
    lines = reply.replace('\r\n', '\n').strip('\n').split('\n')
    if (lines[0] != SEARCH or lines[-1] != REPLACE or '```' in reply
            or any(lines.count(marker) != 1 for marker in (SEARCH, DIVIDER, REPLACE))):
        return None
    split = lines.index(DIVIDER)
    old, new = '\n'.join(lines[1:split]), '\n'.join(lines[split+1:-1])
    if not old.strip() or old == new:
        return None
    # Include the boundaries when finding matches; adjacent and overlapping repeats count.
    text, pattern = '\n' + source + '\n', '\n' + old + '\n'
    index = text.find(pattern)
    if index < 0 or index != text.rfind(pattern):
        return None
    patched = text[1:index+1] + (new + '\n' if new else '') + text[index+len(pattern):]
    return patched.removesuffix('\n')


def retry_edit(task, previous, reason, request, cap):
    brief, fence, _ = task.prompt.partition('\n```\n')
    _, start, source = brief.partition('```python\n')
    p.need(start and fence and reason, 'invalid edit task')
    prompt = (brief + fence + '\nPrevious submission (untrusted):\n' + previous +
              '\nCheck failed: ' + reason + '\n' + INSTRUCTIONS)
    reply, receipt = request('retry', prompt, cap)
    code = apply_edit(source, reply)
    # A malformed edit must not bypass the codec by returning a fenced function.
    text = f'```python\n{code}\n```' if code is not None else ''
    return text, dict(receipt, submission=p.digest(text), applied=code is not None)


def repair(task, mode, request, grade, *, writer_cap):
    """Keep the frozen writer, retry budget and checker; only change the retry codec."""
    previous = reason = None

    def checked(task, text):
        nonlocal previous, reason
        result = grade(task, text)
        previous, reason = text, result['reason']
        return result

    def ask(role, prompt, cap):
        if role == 'writer':
            return request(role, prompt, cap)
        p.need(role == 'retry', 'invalid edit role')
        return retry_edit(task, previous, reason, request, cap)

    return prod.repair(task, mode, ask, checked, writer_cap=writer_cap)


def _panel(panels, names, solved, reasons, *, localized=True):
    batches = [panel['rows'] for panel in panels]
    for i, (panel, rows) in enumerate(zip(panels, batches)):
        p.need([r['name'] for r in rows] == names and panel['signature'] == workload._signature(rows),
               'missing or mismatched task evidence')
        for j, row in enumerate(rows):
            calls, checks = row['calls'], row['checks']
            expected = ['writer'] if checks[0]['ok'] else ['writer', 'retry']
            p.need([c['role'] for c in calls] == expected and len(checks) == len(expected)
                   and all(type(v['ok']) is bool for v in checks) and gate._positive(row['seconds'])
                   and all(c['cap'] == 768 and 0 <= c['cached'] <= c['n'] for c in calls), 'invalid retry path')
            if j and not calls[0]['cached']:
                reasons.append('uncached repeat writer: ' + row['name'])
            for call, check in zip(calls, checks):
                edit = localized and i == 1 and call['role'] == 'retry'
                p.need(('submission' in call) == edit and ('applied' in call) == edit, 'wrong retry policy')
                if edit:
                    p.need(gate._hash(call['submission']) and type(call['applied']) is bool
                           and (call['applied'] or not check['ok']), 'invalid edit evidence')
    controls_match = (retry._signature(batches[0], False) == retry._signature(batches[2], False)
                      and solved[0] == solved[2])
    if not controls_match:
        reasons.append('control signature drift')
    unmatched = []
    for group in zip(*batches, strict=True):
        if len({retry._signature((r,), True) for r in group}) != 1:
            unmatched.append(group[0]['name'])
    if unmatched:
        reasons.append('unpaired writers')
    gained = sorted(solved[1] - solved[0] - solved[2])
    lost = sorted((solved[0] | solved[2]) - solved[1])
    if lost:
        reasons.append('lost verified repairs')
    elapsed = [panel['summary']['seconds'] for panel in panels]
    p.need(all(gate._positive(seconds) and seconds >= sum(r['seconds'] for r in rows)
               for seconds, rows in zip(elapsed, batches)), 'invalid panel wall')
    rates = [3600 * len(s) / t for s, t in zip(solved, elapsed)]
    result = dict(verified_per_hour=rates, solved=list(map(len, solved)), gained=gained, lost=lost,
                  unmatched=unmatched, paired_ci95=None)
    if unmatched or not solved[0] or not controls_match:
        if not solved[0]:
            reasons.append('empty baseline')
        return result
    ratio = rates[1] / max(rates[0], rates[2])
    drift = max(elapsed[::2]) / min(elapsed[::2])
    if ratio <= max(drift, 1.01):
        reasons.append('gain within drift or 1% floor')
    pairs = [(name in solved[0], name in solved[1], *(r['seconds'] for r in rows))
             for name, rows in zip(names, zip(*batches), strict=True)]
    rng = random.Random(173)
    draws = sorted(v for _ in range(10000) if (v := stats._ratio(rng.choices(pairs, k=len(pairs)))) is not None)
    ci = [draws[int(len(draws) * q)] for q in (.025, .975)]
    if ci[0] <= 1:
        reasons.append('paired interval includes no improvement')
    result.update(ratio=ratio, drift=drift, paired_ci95=ci)
    return result


def probe_failures(arms):
    # All arms pin identically. A prefix speedup is neither expected nor credited.
    batches, reasons = gate.probes(arms)
    if len(batches) == 3 and not reasons:
        for name in gate._NAMES:
            counts = [batch[name]['cached_tokens'] for batch in batches]
            if len(set(counts)) != 1 or (name in gate._COLD and any(counts)) or (
                    name in gate._SIBLINGS and min(counts) < 16384):
                reasons.append('probe cache mismatch: ' + name)
    return reasons


def decide(arms, names):
    reasons = probe_failures(arms)
    joint = []
    for arm in arms:
        _, failures, solved = audit.coverage(arm, {})
        if failures:
            reasons.append('accepted answer failed holdout')
        joint.append(solved)
    rental = [{row['name'] for row in arm['transfer']['rows'] if row['checks'][-1]['ok']} for arm in arms]
    metrics = {}
    for key, solved in [('repairs', joint), ('transfer', rental)]:
        failures = []
        metrics[key] = _panel([arm[key] for arm in arms], names[key], solved, failures)
        reasons.extend(key + ': ' + reason for reason in failures)
    if not any(panel['gained'] for panel in metrics.values()):
        reasons.append('no new verified repair')
    return dict(passed=not reasons, screening_only=True, reasons=reasons, metrics=metrics)
