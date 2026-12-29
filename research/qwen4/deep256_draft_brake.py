"""Causal, fixed-schedule draft-prefix screen for the six #31 writers.

This counts observed proposal positions only. It does not simulate subsequent
rounds or infer latency, quality, or a deployable policy.
"""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import math

from deep256_panel import _json, need
from deep256_replay_drafts import replay


_HASHES = {
    'A0': {'schedule.json': 'b119479717b269dca64dc2f3e0aa49676594bcabe793d9f934ec54b9e7270b72',
           'cases.jsonl': 'e49830b97fe5bab4f655e090c5ceab71b3ce42bea87ea9334e5ab13bbe119c4a',
           'panel.json': '0927b719326452a0b7209e64b054524daa9b131bed76b558092a842857aa180c'},
    'B0': {'schedule.json': '802b18957a889e766305ec14634815557a04135a3517457668962ea50ead9834',
           'cases.jsonl': 'fd7c0ecabf4eda829e51d3b7b6f60ac024524b0c308d5eb4703a2241b9dcd127',
           'panel.json': '99ad7083c3ce99f9b920ae3727527988400c63743edc515aff597c31005dfd74'},
}


def _read(source, arm, name):
    data = (source / 'comparison' / arm / name).read_bytes()
    need(sha256(data).hexdigest() == _HASHES[arm][name], 'draft evidence fingerprint mismatch')
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        need(False, 'invalid draft evidence encoding')
    if name.endswith('.json'):
        return _json(text)
    need(text.endswith('\n') and all(text.splitlines()), 'incomplete draft receipts')
    return [_json(line) for line in text.splitlines()]


def _bind_probe(panel, records):
    need(type(panel) is dict and type(panel.get('probe')) is list and
         len(panel['probe']) == len(records) == 9 and
         all(type(row) is dict and type(row.get('at')) in (int, float) and
             math.isfinite(row['at']) for row in records),
         'invalid draft probe roster')
    need(all(a['at'] < b['at'] for a, b in zip(records, records[1:])) and
         [{k: v for k, v in row.items() if k != 'at'} for row in records] == panel['probe'],
         'different or out-of-order draft journal')
    need(panel['probe'][-2].get('name') in ('tool', 'tool0') and
         panel['probe'][-1].get('name') == 'first-writer-latency' and
         panel['probe'][-1].get('finish') == 'stop',
         'invalid draft flush roster')
    return panel['probe'][:-1]


def _fraction(value):
    return {'numerator': value.numerator, 'denominator': value.denominator}


def _score(writers):
    sources = {s: {'offered': 0, 'accepted': 0, 'rejected': 0,
                   'flagged_rounds': 0, 'rejected_removed': 0, 'accepted_change': 0,
                   'expected_rejected_removed': Fraction(), 'expected_accepted_change': Fraction()}
               for s in ('mtp', 'lookup')}
    for writer in writers:
        groups = defaultdict(list)
        previous_failed = False
        for width, source, accepted in writer['schedule']:
            if width > 1:
                row = sources[source]
                row['offered'] += width - 1
                row['accepted'] += accepted
                row['rejected'] += width - 1 - accepted
            if width > 3:
                removed_accepted = max(accepted - 2, 0)
                removed_rejected = width - 3 - removed_accepted
                groups[width].append((source, previous_failed, removed_rejected, removed_accepted))
                if previous_failed:
                    row = sources[source]
                    row['flagged_rounds'] += 1
                    row['rejected_removed'] += removed_rejected
                    row['accepted_change'] -= removed_accepted
            previous_failed = width > 1 and accepted == 0
        # Equal-count sampling is independently uniform within this writer and
        # recorded width, including both sources when they share that width.
        for rounds in groups.values():
            probability = Fraction(sum(flag for _, flag, _, _ in rounds), len(rounds))
            for source, _, rejected, accepted in rounds:
                sources[source]['expected_rejected_removed'] += probability * rejected
                sources[source]['expected_accepted_change'] -= probability * accepted
    totals = {key: sum(row[key] for row in sources.values()) for key in next(iter(sources.values()))}
    eligible = (totals['rejected'] > 0 and totals['accepted'] > 0 and
                10 * totals['rejected_removed'] >= totals['rejected'] and
                200 * -totals['accepted_change'] <= totals['accepted'] and
                totals['rejected_removed'] > totals['expected_rejected_removed'] and
                totals['accepted_change'] >= totals['expected_accepted_change'])
    for row in (*sources.values(), totals):
        for key in ('expected_rejected_removed', 'expected_accepted_change'):
            row[key] = _fraction(row[key])
    return {'sources': sources, 'total': totals, 'screen': eligible}


def study(source):
    arms = {arm: _read(source, arm, 'schedule.json') for arm in _HASHES}
    receipts = {arm: _bind_probe(_read(source, arm, 'panel.json'),
                                 _read(source, arm, 'cases.jsonl')) for arm in _HASHES}
    replay(arms['A0'], arms['B0'], receipts=(receipts['A0'], receipts['B0']))
    result = {arm: _score(arms[arm]['writers']) for arm in _HASHES}
    return {'evidence_sha256': _HASHES, 'arms': result,
            'screen': all(row['screen'] for row in result.values())}
