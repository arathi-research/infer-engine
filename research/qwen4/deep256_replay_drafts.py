"""Validate and compare token-free MTP4 schedules without replaying generation."""
from collections import Counter
from hashlib import sha256
from itertools import islice

import deep256_campaign_costs as costs
from deep256_panel import CONTEXT, _count, need


_WORK = frozenset(costs._work())
_REQUEST = _WORK | {'name', 'n', 'out'}
_TOTALS = _WORK | {'widths', 'sources'}
_WRITER = _REQUEST | {'widths', 'sources', 'schedule', 'fingerprint'}
_ARM = _TOTALS | {'warm', 'writers', 'delimiter'}
_TOOL_NAMES = frozenset(('tool', 'tool0'))
_RESERVED = _TOOL_NAMES | {'warm', 'tool1'}


def _shape(value, fields):
    need(type(value) is dict and value.keys() == fields, 'invalid draft schedule shape')


def _matches(value, expected):
    _shape(value, expected.keys())
    need(all(type(value[k]) is int and value[k] == v for k, v in expected.items()),
         'inconsistent draft schedule totals')


def _prompt(row, cap):
    n = _count(row, 'n', 1)
    need(n + cap <= CONTEXT, 'draft request exceeds context')
    name = row['name']
    need(type(name) is str and costs._NAME.fullmatch(name), 'invalid draft request identifier')
    return name, n


def _warm_fits(rounds, offered, restricted, minimum=0):
    # Lookup offers are 0..5 or 11; before a 3-token prefix only 0..3.
    # For any fixed number of 11-offer rounds the other offers form a
    # contiguous interval. Its upper bound increases with that number.
    full = min(rounds - restricted, (offered - minimum) // costs._MAX_LOOKUP_DRAFTS)
    return 0 <= full and offered <= (11 * full + 5 * (rounds - restricted - full)
                                     + (costs._MTP_WIDTH - 1) * restricted)


def _warm(row):
    _shape(row, _REQUEST)
    name, n = _prompt(row, 32)
    out = _count(row, 'out', 2)
    rounds = _count(row, 'rounds', 1)
    offered, accepted = _count(row, 'offered'), _count(row, 'accepted')
    need(name == 'warm' and out <= 32 and out == 1 + rounds + accepted and accepted <= offered,
         'invalid warm draft counts')
    restricted = min(rounds, max(0, 3 - n))
    # At n=1, accepting a draft in the first round can remove the second
    # restricted round. The first round must then offer at least one draft.
    need(_warm_fits(rounds, offered, restricted) or
         (restricted == 2 and accepted > 0 and _warm_fits(rounds, offered, 1, minimum=1)),
         'impossible warm draft offers')


def _add(work, width, accepted):
    work['rounds'] += 1
    work['offered'] += width - 1
    work['accepted'] += accepted


def _totals(row, work, widths, sources):
    need(all(type(row[k]) is int and row[k] == v for k, v in work.items()),
         'inconsistent draft schedule totals')
    _matches(row['widths'], widths)
    _shape(row['sources'], sources.keys())
    for key, counts in sources.items():
        _matches(row['sources'][key], counts)


def _arm(arm):
    _shape(arm, _ARM)
    _warm(arm['warm'])
    delimiter = arm['delimiter']
    _shape(delimiter, {'name', 'n'})
    name, _ = _prompt(delimiter, 192)
    need(name in _TOOL_NAMES, 'invalid draft delimiter identifier')
    writers = arm['writers']
    need(type(writers) is list and len(writers) == costs._WRITERS, 'invalid draft writer roster')
    work, widths = costs._work(), Counter()
    sources = {source: costs._work() for source in costs._SOURCES}
    names = set()
    output = 0
    for row in writers:
        _shape(row, _WRITER)
        name, n = _prompt(row, 768)
        need(name not in _RESERVED and name not in names, 'invalid draft writer roster')
        names.add(name)
        out = _count(row, 'out', 2)
        steps = row['schedule']
        need(type(steps) is list and 1 <= len(steps) < out <= 768, 'invalid draft writer output or rounds')
        writer, histogram = costs._work(), Counter()
        by_source = {source: costs._work() for source in costs._SOURCES}
        pos, fingerprint = n, sha256()
        for step in steps:
            need(type(step) is list and len(step) == 3, 'invalid draft round shape')
            width, source, accepted = step
            need(type(width) is int and type(source) is str and type(accepted) is int and
                 0 <= accepted < width and
                 ((source == 'single' and width == 1) or
                  (source == 'mtp' and 2 <= width <= costs._MTP_WIDTH) or
                  (source == 'lookup' and pos >= 3 and width in costs._LOOKUP_WIDTHS)),
                 'invalid draft round choice or acceptance')
            pos += accepted + 1
            _add(writer, width, accepted)
            _add(by_source[source], width, accepted)
            histogram[str(width)] += 1
            fingerprint.update(bytes((width, source == 'lookup')))
        # One untraced initial output; each traced round contributes the
        # accepted prefix plus one output, with EOS in the final slot.
        need(out == 1 + pos - n, 'inconsistent draft writer output')
        need(type(row['fingerprint']) is str and row['fingerprint'] == fingerprint.hexdigest(),
             'inconsistent draft choice fingerprint')
        _totals(row, writer, histogram, by_source)
        output += out
        widths.update(histogram)
        for key in work:
            work[key] += writer[key]
            for source in sources:
                sources[source][key] += by_source[source][key]
    _totals(arm, work, widths, sources)
    return dict(widths=dict(widths), sources=sources, out=output, **work)


def _bind(arm, rows):
    costs._receipts(rows)
    for request, receipt in zip((arm['warm'], *arm['writers'], arm['delimiter']), rows, strict=True):
        need(receipt['cached'] == 0, 'draft receipt shows prompt reuse')
        need((request['name'], request['n']) == (receipt['name'], receipt['n']), 'unmatched draft receipt')
        # Only the tool header was reduced. The reducer validates the tool's
        # receipt internally, but its output and draft work cannot bind to it.
        if 'out' in request:
            native = receipt['native']
            need((request['out'], request['offered'], request['accepted']) ==
                 (receipt['out'], native['draft_n'], native['draft_n_accepted']), 'unmatched draft receipt counts')


def replay(control, candidate, *, receipts=None):
    """Replay two reducer results, optionally binding the two ordered receipt lists.

    Arms summarize writers only; ``out`` includes the untraced initial window.
    ``common`` describes fully matching observed rounds (not text or token
    identity); its ``out`` excludes the initial window. Compared rounds include
    a divergent round. Offsets are zero-based from the first traced round's
    output position; ``None`` means no divergence. Without receipts, order is
    only paired between arms, not independently authenticated.
    """
    left, right = _arm(control), _arm(candidate)
    for key in ('warm', 'delimiter'):
        a, b = control[key], candidate[key]
        need((a['name'], a['n']) == (b['name'], b['n']), 'unpaired draft auxiliary requests')
    if receipts is not None:
        need(type(receipts) in (tuple, list) and len(receipts) == 2, 'expected paired draft receipt lists')
        _bind(control, receipts[0])
        _bind(candidate, receipts[1])
    compared = costs.compare(control, candidate)
    common = dict(out=0, compared_rounds=0, **costs._work())
    writers = []
    for ordinal, (row, finding) in enumerate(zip(control['writers'], compared['writers'], strict=True), 1):
        kind, rounds = finding['kind'], finding['compared_rounds']
        kept = rounds - (kind in ('choice', 'acceptance_split'))
        offset = 0
        for width, _, accepted in islice(row['schedule'], kept):
            _add(common, width, accepted)
            offset += accepted + 1
        common['compared_rounds'] += rounds
        common['out'] += offset
        diagnostic = dict(writer=ordinal, kind=kind, compared_rounds=rounds, offset=None if kind == 'same' else offset)
        if kind == 'choice':
            diagnostic.update(before=finding['control'], after=finding['candidate'])
        writers.append(diagnostic)
    return dict(changed_writers=compared['changed_writers'], writers=writers, control=left, candidate=right, common=common)
