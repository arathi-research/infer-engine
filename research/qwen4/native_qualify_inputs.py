"""Reconstruct the full repair panel with saved prefixes for both placements."""
import native_first_inputs as first
import native_inputs as native
import native_repair_inputs as repair
import native_session_inputs as sessions

CASES = repair.CASES
NROWS = repair.NROWS


def _build(marker, reference):
    diagnostic = repair._build(marker, reference)
    requests = diagnostic['requests']
    requests['A'] = [dict(row) for row in requests['B']]
    return diagnostic


def make_plan(previous, reference):
    """Use only the marker from the validated #219 diagnostic."""
    first.check_plan(previous, reference)
    return _build(previous['marker'], reference)


def check_plan(diagnostic, reference):
    """Rebuild #213 B independently of both saved request lists and all specs."""
    if type(diagnostic) is not dict or not native._same(diagnostic, _build(diagnostic.get('marker'), reference)):
        raise ValueError('qualification input plan drift')


def preflight(diagnostic, reference, binary, binary_sha, pack):
    """Check the shared chat batch with the linked tokenizer once."""
    sessions._preflight(diagnostic, reference, binary, binary_sha, pack, check_plan)
