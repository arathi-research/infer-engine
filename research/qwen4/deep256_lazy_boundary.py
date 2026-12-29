"""Structural checkpoints for the small, cold, text-only stock writer batch."""
from itertools import islice

from deep256_panel import need


_TURN = 248045
_ROOT = 2048
_PERIOD = 16384


def _cuts(ids, public):
    # generate.cpp:21598-21669: six checkpoints, no tail role, message opt-in
    # or pin. The root search stops at the FIRST marker even if too early.
    first = last = 0
    for i, token in enumerate(ids):
        need(type(token) is int and 0 <= token < 248320 and not 248053 <= token <= 248057,
             'invalid or non-text writer token')
        if i and token == _TURN:
            first = first or i
            last = i
    cuts = set()
    if _ROOT <= first < last and first <= public:
        cuts.add(first)
    if 0 < last <= public:
        cuts.add(last)
    return cuts


def analyze(rows):
    """Intersect existing cuts, never extending scope to incidental shared text."""
    need(type(rows) is list and len(rows) >= 2, 'missing sibling writers')
    seen = set()
    for i, row in enumerate(rows):
        need(type(row) in (tuple, list) and len(row) == 3, 'invalid writer row')
        ids, public, legacy = row
        # Below the first periodic checkpoint, each part fits the observed
        # 32768 cap even rounded up to 256 (generate.cpp:11285,14957-14962).
        # A near-tail save at a chunk end cannot introduce an interior cut.
        need(type(ids) in (tuple, list) and len(ids) < _PERIOD and
             type(public) is int and type(legacy) is int and 0 < legacy < public < len(ids) - 1,
             'unsupported writer length or prefix limits')
        cuts = _cuts(ids, public)
        if not i:
            reference, declared, pin = row
            common = cuts
        else:
            need(public == declared and legacy == pin and
                 all(ids[j] == reference[j] for j in range(public)), 'inconsistent public snapshot')
            common.intersection_update(cuts)
        # Only the suffix can distinguish writers once the scope has matched.
        seen.add(tuple(islice(ids, public, None)))
        need(len(seen) == i + 1, 'duplicate writer')
    return dict(public_tokens=declared, natural_tokens=max(common, default=0), legacy_pin_tokens=pin)
