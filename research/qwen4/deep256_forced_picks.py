"""Bounded diagnostics for the 29-row forced-continuation log experiment.

Inputs are native text, not file names. Digests are stable equality labels, not
secrets: the token vocabulary is small enough to brute-force them. Keep the
read_picks result private; compare_picks publishes no token identity labels.
"""
from decimal import Decimal
import hashlib
import math
import re

from deep256_panel import need

VOCAB = 248320
END = 248046
_ARMS = ('A1', 'B1', 'B2', 'A2')
_INT = r'(?:0|[1-9][0-9]*)'
_F9 = r'-?(?:0|[1-9][0-9]*)\.[0-9]{9}'
_F6 = r'-?(?:0|[1-9][0-9]*)\.[0-9]{6}'
_LINE = re.compile(rf'({_INT})\t({_INT})\t({_F9})\t({_INT})\t({_F9})\t([01])\t({_F9})\t({_F9}|nan)\t({_INT}):({_F6})\t({_INT}):({_F6})')
# A six-place and nine-place print can differ by half of each print unit.
_ROUND = Decimal('0.000000501')


def _label(token):
    return hashlib.sha256(('strata-pick-v1:' + str(token)).encode('ascii')).hexdigest()


def _token(token):
    return type(token) is int and 0 <= token < VOCAB


def _nano(value):
    sign, digits, exponent = value.as_tuple()
    coefficient = int(''.join(map(str, digits)))
    scaled = coefficient * 10 ** (exponent + 9)
    return -scaled if sign else scaled


def _lines(text, count):
    need(type(text) is str and len(text) <= count * 512, 'invalid log size')
    need(text.endswith('\n'), 'incomplete log')
    lines = text.splitlines()
    need(len(lines) == count, 'unexpected log rows')
    return lines


def _row(line, position, target):
    m = _LINE.fullmatch(line)
    need(m is not None, 'invalid log row')
    pos, tgt, lp, top, top_lp, match, extra, without, k1, p1, k2, p2 = m.groups()
    pos, tgt, top, k1, k2 = map(int, (pos, tgt, top, k1, k2))
    need(pos == position and tgt == target, 'unexpected position or target')
    need(all(_token(v) for v in (tgt, top, k1, k2)), 'invalid vocabulary id')
    need(k1 != k2 and (match == '1') == (top == tgt), 'invalid match or top two')
    lp, top_lp, extra, p1, p2 = map(Decimal, (lp, top_lp, extra, p1, p2))
    without = None if without == 'nan' else Decimal(without)
    need(all(Decimal('-1e40') <= v <= 0 for v in (lp, top_lp, extra, p1, p2)) and
         (without is None or Decimal('-1e40') <= without <= 0), 'invalid log probability')
    need(lp <= top_lp and extra <= top_lp and p1 >= p2 and
         abs(p1 - top_lp) <= _ROUND, 'inconsistent ranking')
    need(math.exp(float(p1)) + math.exp(float(p2)) <= 1.0000011, 'inconsistent probability mass')
    # partial_sort can omit the lowest-ID argmax when three or more logits tie.
    need(top == k1 or abs(p2 - top_lp) <= _ROUND, 'inconsistent top identity')
    if tgt == top:
        need(lp == top_lp, 'inconsistent target score')
    if tgt == k1:
        need(abs(lp - p1) <= _ROUND, 'inconsistent target score')
    elif tgt == k2:
        need(abs(lp - p2) <= _ROUND, 'inconsistent target score')
    else:
        need(lp <= p2 + _ROUND, 'target outside top two')
    if END == tgt:
        need(extra == lp and without is None, 'inconsistent extra score')
    else:
        need(without is not None or (top == END and extra == 0), 'unexpected missing excluded score')
        need(without is None or without >= lp, 'inconsistent excluded score')
    if END == top:
        need(extra == top_lp, 'inconsistent extra score')
    if END == k1:
        need(abs(extra - p1) <= _ROUND, 'inconsistent extra score')
    elif END == k2:
        need(abs(extra - p2) <= _ROUND, 'inconsistent extra score')
    else:
        need(extra <= p2 + _ROUND, 'extra outside top two')
    return {'top1': _label(top), 'target_logp_nano': _nano(lp),
            'top1_logp_nano': _nano(top_lp), 'gap_nano': _nano(p1) - _nano(p2),
            'extra_logp_nano': _nano(extra),
            'without_extra_logp_nano': None if without is None else _nano(without),
            'forced_agrees': bool(int(match))}


def read_picks(prompt, follow, *, targets):
    """Validate prompt rows 0..26 and follow rows 27..28; return private labels and scores."""
    need(type(targets) is list and len(targets) == 29 and
         all(_token(t) for t in targets) and targets[-1] == END, 'invalid targets')
    lines = _lines(prompt, 27) + _lines(follow, 2)
    rows = [_row(line, pos, targets[pos]) for pos, line in enumerate(lines)]
    # Hash the entire ordered target sequence to reject mismatched comparisons.
    target_digest = hashlib.sha256(b''.join(t.to_bytes(4, 'big') for t in targets)).hexdigest()
    return {'target_digest': target_digest, 'rows': rows}


def compare_picks(arms):
    """Compare four private results; positions are verifier row indices, not token IDs."""
    need(type(arms) is dict and set(arms) == set(_ARMS), 'invalid arms')
    need(all(type(arms[a]) is dict and set(arms[a]) == {'target_digest', 'rows'} and
             type(arms[a]['target_digest']) is str and
             re.fullmatch(r'[0-9a-f]{64}', arms[a]['target_digest']) and
             type(arms[a]['rows']) is list and len(arms[a]['rows']) == 29
             for a in _ARMS), 'invalid arm result')
    need(len({arms[a]['target_digest'] for a in _ARMS}) == 1, 'different targets')
    fields = ('top1', 'target_logp_nano', 'top1_logp_nano', 'gap_nano',
              'extra_logp_nano', 'without_extra_logp_nano', 'forced_agrees')
    scores = ('target_logp_nano', 'top1_logp_nano', 'extra_logp_nano', 'without_extra_logp_nano')
    need(all(type(row) is dict and set(row) == set(fields) and type(row['forced_agrees']) is bool
             and isinstance(row['top1'], str) and re.fullmatch('[0-9a-f]{64}', row['top1'])
             and type(row['gap_nano']) is int and 0 <= row['gap_nano'] <= 10**49
             and all((k == 'without_extra_logp_nano' and row[k] is None) or
                     (type(row[k]) is int and -10**49 <= row[k] <= 0) for k in scores)
             for a in _ARMS for row in arms[a]['rows']), 'invalid arm rows')

    def first(a, b, field, lo, hi):
        return next((i for i in range(lo, hi) if arms[a]['rows'][i][field] != arms[b]['rows'][i][field]), None)

    pairs = (('A1', 'A2'), ('B1', 'B2'), ('A1', 'B1'), ('A1', 'B2'), ('A2', 'B1'), ('A2', 'B2'))
    comparisons = {}
    for a, b in pairs:
        regions = {}
        for name, lo, hi in (('prompt', 0, 27), ('first_completion', 27, 28), ('following_decode', 28, 29)):
            diffs = {f: first(a, b, f, lo, hi) for f in fields}
            positions = [x for x in diffs.values() if x is not None]
            regions[name] = {'first_difference': min(positions) if positions else None,
                             'first_by_field': diffs}
        comparisons[a + '_vs_' + b] = regions
    # Positions are inspected in order. Never attribute a difference at or
    # after the first unstable distribution, even if a later row reconverges.
    frontier = None
    for pos, (a, b, c, d) in enumerate(zip(*(arms[k]['rows'] for k in ('A1', 'A2', 'B1', 'B2')))):
        if a != b or c != d:
            break
        if a != c:
            frontier = pos
            break
    return {'comparisons': comparisons, 'first_repeatable_position': frontier,
            'repeatable': {'A': all(arms['A1']['rows'][i] == arms['A2']['rows'][i] for i in range(29)),
                           'B': all(arms['B1']['rows'][i] == arms['B2']['rows'][i] for i in range(29))},
            'forced_agreement': {a: [arms[a]['rows'][i]['forced_agrees'] for i in (27, 28)] for a in _ARMS}}
