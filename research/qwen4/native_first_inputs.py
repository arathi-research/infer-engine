"""Reconstruct the authenticated GDN requests for fixed-slot placement."""
import native_gdn_inputs as gdn

CASES = gdn.CASES
STARTS = gdn.STARTS
NROWS = gdn.NROWS


def make_plan(previous, reference):
    gdn.check_plan(previous, reference)
    return previous


def check_plan(diagnostic, reference):
    gdn.check_plan(diagnostic, reference)


def preflight(diagnostic, reference, binary, binary_sha, pack):
    gdn.preflight(diagnostic, reference, binary, binary_sha, pack)
