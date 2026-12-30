"""Validate the payback panel without granting execution or grading authority."""

from time import monotonic_ns

import native_boundary as boundary
import native_coding as coding
import native_inputs as inputs
import native_payback_inputs as payback
import native_repair_oracle as repair
import native_session_oracle as session


_HITS = (1, 2, 5, 6, 9, 10, 12)
_REPEATED = ((4, 0), (5, 1), (6, 2), (7, 3),
             (8, 0), (9, 1), (10, 2), (11, 2), (12, 2))


def _control(row, ordinal, rows, marker):
    if marker in row['text'].lower():
        raise ValueError('private marker present in payback output')
    if row['finish_reason'] != 'stop':
        raise ValueError('payback output did not finish naturally')
    if ordinal in (3, 7) and (row['text'] != inputs._ANSWER or row['stop_id'] != boundary._STOPS[1]):
        raise ValueError('incorrect payback reset control')


def validate_grade(verdict):
    """Validate the three named, timed verdicts in frozen order."""
    repair._validate_grade(verdict, payback.CASES)


def check(diagnostic, bundles, reference, *, grade=False):
    """Check an ordered arm prefix; grading requires a complete equal panel."""
    arms = repair._inventory(bundles, grade)
    payback.check_plan(diagnostic, reference)
    evidence, metrics = {}, {}
    for arm, bundle in bundles.items():
        evidence[arm], metrics[arm] = session._read_rows(
            arm, bundle, diagnostic, reference, continuations=(),
            captures=payback.STARTS, hits=_HITS, control=_control)
    difference = session._compare_rows(evidence, payback.NROWS, _REPEATED)
    verdict = None
    if grade:
        if arms != inputs.ORDER or difference is not None or type(reference) is not coding.Reference:
            raise ValueError('payback grading requires a full exact comparison and authentic tokenizer')
        verdict = repair._grade(evidence, enumerate(payback.CASES), monotonic_ns)
        validate_grade(verdict)
    return dict(difference=difference, metrics=dict(arms=metrics), coding=verdict)
