"""Untimed per-writer divergence census for authenticated arena brackets."""
import deep256_arena_score as arena
import deep256_select_inputs as inputs
from deep256_panel import need

_ORDER = ('A1', 'B1', 'B2', 'A2')
_STOCK = ('A1', 'A2')
_FULL = ('B1', 'B2')
_FIELDS = ('offers', 'acceptances', 'suffix', 'lengths', 'answer', 'solve')


def _bracket(arms, audits):
    need(isinstance(arms, dict) and set(arms) == set(_ORDER) and
         isinstance(audits, dict) and set(audits) == set(_ORDER), 'invalid bracket roster')
    records, suffixes = {}, {}
    for label in _ORDER:
        records[label] = arena.rows(arms[label])
        audit = audits[label]
        need(isinstance(audit, dict) and isinstance(audit.get('suffix_by_request'), list)
             and len(audit['suffix_by_request']) == 24 and
             all(type(n) is int and n >= 0 for n in audit['suffix_by_request']),
             'invalid suffix exposure')
        suffixes[label] = audit['suffix_by_request']
        for row in records[label]:
            need(isinstance(row, dict) and isinstance(row.get('native'), dict), 'invalid native receipt')
            native = row['native']
            present = ('draft_n' in native, 'draft_n_accepted' in native)
            need(present[0] == present[1], 'incomplete native draft receipt')
            if present[0]:
                offered, accepted = native['draft_n'], native['draft_n_accepted']
                need(type(offered) is int and type(accepted) is int and 0 <= accepted <= offered,
                     'invalid native draft counts')
        for row in records[label][1:-1]:
            need(all(k in row for k in ('name', 'request', 'prompt', 'n', 'out', 'cached', 'thought',
                                         'finish', 'answer', 'primary', 'holdout', 'verified', 'code'))
                 and type(row['verified']) is bool, 'incomplete writer receipt')
            native = row['native']
            need(all(type(row[k]) is int and row[k] >= 0 for k in ('n', 'out', 'cached')) and
                 all(type(native.get(k)) is int and native[k] >= 0
                     for k in ('prompt_n', 'predicted_n', 'cache_n')) and
                 native['prompt_n'] + native['cache_n'] == row['n'] and
                 native['cache_n'] == row['cached'] and native['predicted_n'] == row['out'],
                 'native writer counts do not reconcile')
    base = records['A1']
    for label in _ORDER:
        need(all(all(a[k] == b[k] for k in ('name', 'request', 'prompt'))
                 for a, b in zip(base[1:-1], records[label][1:-1], strict=True)),
             'unpaired writer identities')

    def compare(left, right):
        counts = dict.fromkeys(_FIELDS, 0)
        first = dict.fromkeys(_FIELDS, None)
        missing = 0
        for i in range(1, 23):
            a, b = records[left][i], records[right][i]
            an, bn = a['native'], b['native']
            exposed = 'draft_n' in an and 'draft_n' in bn
            missing += not exposed
            differences = {
                'offers': exposed and an['draft_n'] != bn['draft_n'],
                'acceptances': exposed and an['draft_n_accepted'] != bn['draft_n_accepted'],
                'suffix': suffixes[left][i] != suffixes[right][i],
                'lengths': any(a[k] != b[k] for k in ('n', 'out', 'cached', 'thought', 'finish')),
                'answer': a['answer'] != b['answer'],
                'solve': any(a[k] != b[k] for k in ('primary', 'holdout', 'verified', 'code')),
            }
            for field, differs in differences.items():
                if differs:
                    counts[field] += 1
                    if first[field] is None:
                        first[field] = i
        return dict(changed=counts, first_writer=first, missing_exposure=missing,
                    exact=missing == 0 and not any(counts.values()))

    within = {'stock': compare(*_STOCK), 'full': compare(*_FULL)}
    crossings = {a + '_' + b: compare(a, b) for a in _STOCK for b in _FULL}
    losses = recoveries = ambiguous = 0
    for i in range(1, 23):
        stock = [records[label][i]['verified'] for label in _STOCK]
        full = [records[label][i]['verified'] for label in _FULL]
        if stock == [True, True] and full == [False, False]:
            losses += 1
        elif stock == [False, False] and full == [True, True]:
            recoveries += 1
        elif len(set(stock)) > 1 or len(set(full)) > 1:
            ambiguous += 1
    totals = {}
    for label in _ORDER:
        writers = records[label][1:-1]
        exposed = [r for r in writers if 'draft_n' in r['native']]
        totals[label] = dict(writers=22, exposed=len(exposed),
                             offers=sum(r['native']['draft_n'] for r in exposed),
                             acceptances=sum(r['native']['draft_n_accepted'] for r in exposed),
                             suffix=sum(suffixes[label][1:-1]),
                             generated=sum(r['out'] for r in writers),
                             verified=sum(r['verified'] for r in writers))
    return dict(arms=totals, within=within, crossings=crossings,
                stable_losses=losses, stable_recoveries=recoveries, ambiguous_solves=ambiguous,
                exact=all(p['exact'] for p in (*within.values(), *crossings.values())))


def study(source):
    """Analyze original and optionally independently authenticated matched evidence."""
    need(isinstance(source, tuple) and len(source) == 2, 'expected original and optional matched sources')
    original_path, matched_path = source
    arms, audits, _timing, original_hash = inputs.original(original_path)
    original = _bracket(arms, audits)
    result = dict(screen=False, original_evidence_sha256=original_hash,
                  matched_evidence_sha256=None, original=original, matched=None)
    if matched_path is not None:
        arms, audits, _timing, matched_hash = inputs.matched(matched_path)
        matched = _bracket(arms, audits)
        result.update(matched_evidence_sha256=matched_hash, matched=matched, screen=matched['exact'])
    return result
