"""Exact-reply diagnostics for one replayed retry, not a population speed test."""
from collections import Counter
from math import comb
import re
from statistics import median

from deep256_panel import need

ROLES = ('aligned', 'writer', 'retry')
REPEATS = 8
PROMPT = re.compile(r'^strata serve: prompt (\d+) tokens = (\d+) reused .*?, (\d+) generated in .*?, drafts accepted (\d+) of (\d+),')
SUFFIX = re.compile(r'^strata serve: suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted$')


def first_difference(left, right):
    """One-based position, including the first token missing from a shorter reply."""
    for i, (x, y) in enumerate(zip(left, right), 1):
        if x != y:
            return i
    return None if len(left) == len(right) else 1 + min(len(left), len(right))


def attribute(log, rows, lookup):
    # Strata prints the optional suffix line AFTER the associated prompt summary.
    prompts = []
    for line in log.splitlines():
        if m := PROMPT.match(line):
            prompts.append([tuple(map(int, m.groups())), None])
        elif m := SUFFIX.match(line):
            need(prompts and prompts[-1][1] is None, 'orphan or duplicate suffix counters')
            prompts[-1][1] = tuple(map(int, m.groups()))
    need(len(prompts) == len(rows) + 3, 'missing warmup, seed, prime or measured prompt')
    need(lookup == any(s is not None for _,s in prompts), 'suffix setting did not take effect')
    for row, (counts, suffix) in zip(rows, prompts[3:], strict=True):
        need(counts == tuple(row[k] for k in ('n','cached','out','accepted','offered')), 'request/log mismatch')
        windows, accepted, offered = suffix or (0,0,0)
        need(0 <= accepted <= offered <= row['offered'] and accepted <= row['accepted'], 'invalid suffix counts')
        row.update(suffix_windows=windows, suffix_accepted=accepted, suffix_offered=offered)
    need(not lookup or any(r['suffix_windows'] for r in rows if r['role']=='retry'), 'no retry lookup exposure')


def summarize(rows):
    need([r['role'] for r in rows] == list(ROLES)*REPEATS, 'incomplete triplets')
    result = {}
    for role in ROLES:
        group = [r for r in rows if r['role']==role]
        need(len({r['body'] for r in group}) == 1, 'different replay inputs')
        counts = Counter((r['answer'],r['end']) for r in group)
        pairs = comb(len(group),2)
        disagree = pairs - sum(comb(n,2) for n in counts.values())
        result[role] = dict(body=group[0]['body'], distinct=len(counts), disagree=disagree, pairs=pairs,
                            passed=sum(r['ok'] for r in group), median_wall_s=median(r['wall_s'] for r in group),
                            median_decode_tps=median(r['tps'] for r in group),
                            suffix_windows=sum(r['suffix_windows'] for r in group),
                            suffix_accepted=sum(r['suffix_accepted'] for r in group),
                            suffix_offered=sum(r['suffix_offered'] for r in group))
    return result


def decide(left, trial, right):
    for role in ROLES:
        need(left[role]['body'] == trial[role]['body'] == right[role]['body'], 'unmatched arms')
    reasons = []
    if min(left['retry']['distinct'], right['retry']['distinct']) < 2:
        reasons.append('divergence not reproduced within both controls')
    if trial['retry']['distinct'] != 1:
        reasons.append('lookup-off retry diverged')
    for role in ROLES:
        if trial[role]['passed'] < max(left[role]['passed'], right[role]['passed']):
            reasons.append('lost verified passes: ' + role)
    return dict(stabilization_signal=not reasons, reasons=reasons, deployment=False)
