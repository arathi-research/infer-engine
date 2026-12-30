"""Reconstruct the authenticated payback save/reuse panel for both placements."""
import native_inputs as native
import native_payback_inputs as payback
import native_session_inputs as sessions

CASES = payback.CASES
STARTS = (0, 4, 8)
NROWS = 13


def _build(marker, reference):
    panel = payback._build(marker, reference)
    panel['requests']['A'] = [dict(row) for row in panel['requests']['B']]
    return panel


def make_plan(previous, reference):
    payback.check_plan(previous, reference)
    return _build(previous['marker'], reference)


def check_plan(diagnostic, reference):
    if type(diagnostic) is not dict or not native._same(diagnostic, _build(diagnostic.get('marker'), reference)):
        raise ValueError('GDN plan drift')


def preflight(diagnostic, reference, binary, binary_sha, pack):
    sessions._preflight(diagnostic, reference, binary, binary_sha, pack, check_plan)
