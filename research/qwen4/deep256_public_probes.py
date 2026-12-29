"""One contract-derived public diagnostic per hard control, not a holdout replacement."""
import json
from pathlib import Path

import deep256_hard_controls as controls
import deep256_panel as p
import deep256_prefix_audit as audit
import deep256_repairs as repairs


# Frozen from the written contracts. Each entry is (positional args, hand-derived result).
_CASES = {
    'dispatch': {
        # After the first exact fill, another tie is on remaining, not initial, capacity.
        'dsp_assign': (
            [[['z', 'press', 5], ['a', 'press', 7], ['f', 'press', 5], ['s', 'seal', 3]],
             [['later', 'press', 3, 6, 12], ['first', 'press', 2, 6, 10],
              ['stale', 'press', 4, 9, 9], ['fill', 'press', 3, 6, 12],
              ['exact', 'press', 5, 5, 11], ['oversize', 'seal', 4, 4, 10],
              ['seal', 'seal', 3, 3, 10], ['tail', 'press', 2, 2, 10]], 10],
            [['first', 'z'], ['later', 'z'], ['fill', 'f'], ['exact', 'a'],
             ['seal', 's'], ['tail', 'a']],
        ),
        # r expires before its same-time renew, while live survives via its earlier renew.
        'dsp_leases': (
            [[[1, 'acquire', 'r', 'a', 5], [2, 'acquire', 'r', 'b', 20],
              [3, 'renew', 'r', 'a', 0], [4, 'renew', 'r', 'b', 9],
              [4, 'acquire', 'live', 'a', 3], [5, 'renew', 'r', 'a', 2],
              [6, 'renew', 'live', 'a', 4], [7, 'renew', 'r', 'a', 4],
              [7, 'acquire', 'r', 'b', 5], [7, 'release', 'r', 'a', 0],
              [7, 'acquire', 'end', 'a', 1], [7, 'acquire', 'anchor', 'b', 4]], 8],
            [['anchor', 'b', 11], ['live', 'a', 10], ['r', 'b', 12]],
        ),
        # The cheap route is ineligible for skip but still has its original capacity for take.
        'dsp_routes': (
            [[['z', 'east', 4, 7, True], ['a', 'east', 4, 5, True],
              ['cheap', 'east', 2, 3, True], ['offline', 'east', 1, 12, False],
              ['other', 'west', 1, 10, True]],
             [['skip', 'east', 5, 3], ['take', 'east', 2, 2], ['drain', 'east', 2, 4],
              ['tie', 'east', 3, 4], ['spill', 'east', 4, 4], ['last', 'east', 1, 2],
              ['west', 'west', 10, 1]]],
            [['take', 'cheap'], ['drain', 'z'], ['tie', 'z'], ['spill', 'a'],
             ['last', 'cheap'], ['west', 'other']],
        ),
        # The due-8 jobs sort by deadline, with the two deadline-8 jobs retaining input order.
        'dsp_retry': (
            [[['tie-z', 1, 2, 3, 8, False], ['by-deadline', 2, 0, 2, 12, False],
              ['too-late', 2, 1, 2, 8, False], ['early', 0, 2, 1, 20, False],
              ['tie-a', 0, 3, 5, 8, False], ['at-now', 1, 5, 2, 9, False],
              ['over-limit', 3, 0, 1, 20, False], ['future', 2, 3, 2, 20, False],
              ['cancelled', 0, 0, 1, 20, True]], 9, 3],
            ['early', 'tie-z', 'tie-a', 'by-deadline', 'at-now'],
        ),
        # The oversized seal does not split a/b; c/d instead hits the count limit below capacity.
        'dsp_batches': (
            [[['a', 'press', 2], ['skip', 'seal', 7], ['b', 'press', 4], ['c', 'press', 1],
              ['d', 'press', 1], ['e', 'press', 1], ['f', 'seal', 2], ['g', 'seal', 5],
              ['h', 'seal', 1], ['i', 'press', 1]], 6, 2],
            [['a', 'b'], ['c', 'd'], ['e'], ['f'], ['g', 'h'], ['i']],
        ),
        # Rejections leave the slate intact. The first removal prefix ends at b, not a.
        'dsp_preempt': (
            [[['a', 2, 2], ['b', 2, 2], ['c', 3, 3], ['d', 1, 1]],
             [['rejected', 3, 8], ['direct', 0, 1], ['first', 4, 4], ['second', 3, 4],
              ['third', 5, 5]], 9],
            [['first', 'third'], ['direct', 'd', 'b', 'a', 'c'], ['rejected', 'second']],
        ),
    },
    'settlement': {
        # The day-5 bookings consume a, then z; y uses late by amount despite the larger day gap.
        'stl_match_deposits': (
            [[['late', 'm', 8, -99], ['z', 'm', 4, -101], ['a', 'm', 4, -101],
              ['closest-day', 'm', 6, -102], ['other', 'n', 5, -100], ['sign', 'm', 5, 100],
              ['single', 'm', 9, -98], ['old', 'm', 2, -100]],
             [['y', 'm', 6, -100], ['b', 'm', 5, -100], ['a', 'm', 5, -100],
              ['u', 'm', 9, -98], ['none', 'n', 8, -101]], 2, 2],
            [[['a', 'a', -1], ['b', 'z', -1], ['y', 'late', 1], ['none', None, None],
              ['u', 'single', 0]], ['old', 'other', 'sign', 'closest-day']],
        ),
        # The future-effective winner suppresses reserve; advance is not retried after payment.
        'stl_roll_balances': (
            [[['C', 0, 0], ['A', 10, 4], ['B', 3, 2]],
             [['reserve', 2, 5, 7, 'A', 'B', 1], ['payment', 4, 5, 3, 'A', 'B', 6],
              ['payment', 4, 4, 2, 'A', 'C', 5], ['payment', 4, 5, 2, 'A', 'C', 6],
              ['reserve', 1, 4, 1, 'A', 'C', 3], ['advance', 5, 6, 1, 'A', 'C', 6],
              ['advance', 1, 5, 2, 'B', 'C', 2], ['refund', 1, 5, 3, 'B', 'A', 7]], 5],
            [[['A', 11], ['B', 2], ['C', 0]], ['payment', 'refund'], ['advance']],
        ),
        # Capture on x's last day settles 2, and the next day its remaining 7 funds w.
        'stl_reserve_register': (
            [[['z', 7], ['a', 12]],
             [[4, 'capture', 'x', 'a', 2, 0], [3, 'open', 'x', 'a', 9, 4],
              [3, 'open', 'z', 'z', 4, 5], [4, 'capture', 'x', 'z', 1, 4],
              [4, 'open', 'y', 'a', 4, 6], [5, 'open', 'w', 'a', 10, 6],
              [6, 'void', 'w', 'a', 999, 0], [6, 'open', 'b', 'a', 10, 6],
              [7, 'void', 'b', 'a', 0, 0]], 6],
            [[['a', 0, 2], ['z', 7, 0]], [['b', 'a', 10, 6]], [1, 2, 0, 5, 6, 7]],
        ),
        # run/X targets -2 from floors totaling -3, so only a gains a cent. W is below half.
        'stl_fx_postings': (
            [[['z', 'run', 'X', -1], ['p', 'side', 'X', 1], ['b', 'run', 'X', -2],
              ['k', 'run', 'Y', 3], ['a', 'run', 'X', -1], ['m', 'run', 'Y', -2],
              ['c', 'run', 'X', 1], ['q', 'side', 'X', 0], ['near', 'run', 'W', 1]],
             [['X', 1, 2], ['Y', 2, 3], ['W', 4503599627370495, 9007199254740991]]],
            [['z', -1], ['p', 1], ['b', -1], ['k', 2], ['a', 0], ['m', -1], ['c', 0],
             ['q', 0], ['near', 0]],
        ),
        # A and B start deficient. A's second removal makes C deficient, but B goes next.
        'stl_close_cycle': (
            [[['D', 1, 0], ['C', 0, 0], ['B', 1, 1], ['A', 1, 1]],
             [['a-low', 1, 'A', 'B', 3], ['b-keep', 1, 'B', 'A', 2],
              ['a-tie-old', 4, 'A', 'C', 2], ['c-back', 0, 'C', 'A', 2],
              ['a-tie-new', 4, 'A', 'D', 2], ['b-remove', 3, 'B', 'D', 4],
              ['d-back', 1, 'D', 'B', 1]]],
            [[['A', 1], ['B', 2], ['C', 0], ['D', 0]], ['d-back'],
             ['a-tie-new', 'a-tie-old', 'b-remove', 'c-back', 'a-low', 'b-keep']],
        ),
        # Both rank-2 first pages reach end; index 1 wins before the next page's rank matters.
        'stl_rebuild_journal': (
            [6, 20, [[8, 1, 23, 2, 25], [7, 2, 20, 3, 23], [7, 2, 20, 4, 24],
                     [9, 0, 25, -25, 0], [8, 0, 24, -3, 21], [9, 1, 21, 3, 24],
                     [10, 0, 0, 4, 7], [10, 2, 0, 6, 6], [10, 1, 24, -1, 23],
                     [11, 0, 23, 1, 24], [8, 3, 23, 1, 24], [10, 2, 0, 5, 5],
                     [7, 0, 20, 1, 21]], 10],
            [10, 6, [1, 0, 3, 7]],
        ),
    },
}
_HERE = Path(__file__).resolve().parent
_FILE = Path(__file__).name
_LOADED = repairs._sha((_HERE / _FILE).read_bytes())


def _records():
    records = controls.suites()
    p.need(tuple(records) == tuple(_CASES) and all(
        tuple(record.primary.task.name for record in records[domain]) == tuple(cases)
        for domain, cases in _CASES.items()), 'public probe subject drift')
    return records


def _fixture(record, case):
    base = record.primary
    primary = json.loads(base.cases)
    holdout = json.loads(record.holdout.cases)
    args, _ = case
    p.need(args not in primary['inputs'] and args not in holdout['inputs'],
           'public probe repeats an original case: ' + base.task.name)
    return audit._suite(base.task, base.gold, base.broken, primary['helpers'], (case,))


def _suites(records):
    return {name: _fixture(record, case)
            for domain, group in records.items()
            for record, (name, case) in zip(group, _CASES[domain].items())}


def suites() -> dict[str, repairs._Fixture]:
    """Return the ordered diagnostic fixtures, separate from both original suites."""
    return _suites(_records())


def _source_sha256(source):
    p.need(source.resolve() == _HERE, 'wrong public probe source')
    actual = repairs._sha((source / _FILE).read_bytes())
    p.need(actual == _LOADED, 'public probe source drift')
    controls.manifest(source)
    return actual


def _plan_sha256(fixtures):
    return repairs._sha(repairs._json([
        (name, repairs._sha(fixture.cases), fixture.outputs_sha256) for name, fixture in fixtures.items()
    ]))


def manifest(source: Path) -> dict:
    """Bind the source and, in grading order, each subject and expected output digest."""
    return dict(source_sha256=_source_sha256(source), plan_sha256=_plan_sha256(suites()))


def _grade(fixture, record):
    return tuple(audit.check(fixture, f'```python\n{code.rstrip()}\n```')['ok']
                 for code in (fixture.gold, fixture.broken, record.near_miss))


def _summary(groups):
    domains = {}
    for domain, grades in groups.items():
        tasks = gold_pass = broken_detected = near_miss_detected = 0
        for gold, broken, near_miss in grades:
            tasks += 1
            gold_pass += gold
            broken_detected += not broken
            near_miss_detected += not near_miss
        domains[domain] = dict(tasks=tasks, grades=3*tasks, gold_pass=gold_pass,
                               broken_detected=broken_detected, near_miss_detected=near_miss_detected,
                               screen=gold_pass == tasks and near_miss_detected >= 3)
    totals = {key: sum(row[key] for row in domains.values())
              for key in ('tasks', 'grades', 'gold_pass', 'broken_detected', 'near_miss_detected')}
    return dict(domains=domains, screen=all(row['screen'] for row in domains.values()), **totals)


def study(source: Path = _HERE) -> dict:
    """Grade all 36 frozen answers in isolation; keep only aggregate verdict counts."""
    source_sha256 = _source_sha256(source)
    records = _records()
    fixtures = _suites(records)
    plan_sha256 = _plan_sha256(fixtures)
    grades = {domain: (_grade(fixtures[r.primary.task.name], r) for r in group)
              for domain, group in records.items()}
    return dict(source_sha256=source_sha256, plan_sha256=plan_sha256, **_summary(grades))
