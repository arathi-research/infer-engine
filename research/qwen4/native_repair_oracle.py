"""Validate the repair panel without granting execution or grading authority."""

from time import monotonic_ns

import native_boundary as boundary
import native_coding as coding
import native_inputs as inputs
import native_repair_inputs as repairs
import native_session_oracle as session


_CAPTURE = (0, 7)
_HITS = (*range(1, 6), *range(8, 13))


def _control(row, ordinal, rows, marker):
    if marker in row['text'].lower():
        raise ValueError('private marker present in repair output')
    if ordinal == 6 and (row['text'] != inputs._ANSWER or row['stop_id'] != boundary._STOPS[1]):
        raise ValueError('incorrect repair reset control')


def _read(arm, bundle, diagnostic, reference):
    return session._read_rows(arm, bundle, diagnostic, reference, continuations=(),
                              captures=_CAPTURE, hits=_HITS, control=_control)


def _compare(evidence):
    return session._compare_rows(evidence, repairs.NROWS, ())


def _validate_grade(verdict, cases):
    """Validate named and timed verdicts in the supplied frozen order."""
    if type(verdict) is not list or len(verdict) != len(cases):
        raise ValueError('invalid repair coding verdict inventory')
    for row, (domain, name) in zip(verdict, cases, strict=True):
        boundary._object(row, ('domain', 'name', 'checks', 'primary', 'holdout', 'verified', 'elapsed_ns'))
        if type(row['domain']) is not str or type(row['name']) is not str or (row['domain'], row['name']) != (domain, name):
            raise ValueError('invalid repair coding verdict identity')
        session.validate_grade({key: row[key] for key in ('checks', 'primary', 'holdout', 'verified', 'elapsed_ns')})


def validate_grade(verdict):
    """Validate every named and timed verdict in frozen repair order."""
    _validate_grade(verdict, [case for case in repairs.CASES if case is not None])


def _inventory(bundles, grade):
    if type(bundles) is not dict or type(grade) is not bool:
        raise ValueError('invalid repair inventory')
    arms = tuple(bundles)
    if not arms or arms != inputs.ORDER[:len(arms)]:
        raise ValueError('invalid repair arm order')
    return arms


def _grade(evidence, cases, clock):
    verdict = []
    for ordinal, (domain, name) in cases:
        start = clock()
        _, result = coding._grade_submission(domain, name, evidence['A1'][ordinal]['text'])
        elapsed = clock() - start
        verdict.append(dict(domain=domain, name=name, **result, elapsed_ns=elapsed))
    return verdict


def check(diagnostic, bundles, reference, *, grade=False):
    """Validate an ordered arm prefix; only a complete equal panel can be graded."""
    arms = _inventory(bundles, grade)
    repairs.check_plan(diagnostic, reference)
    evidence, metrics = {}, {}
    for arm, bundle in bundles.items():
        evidence[arm], metrics[arm] = _read(arm, bundle, diagnostic, reference)
    difference = _compare(evidence)
    verdict = None
    if grade:
        if arms != inputs.ORDER or difference is not None or type(reference) is not coding.Reference:
            raise ValueError('repair grading requires a full exact comparison and authentic tokenizer')
        verdict = _grade(evidence, [(i, case) for i, case in enumerate(repairs.CASES)
                                    if case is not None], monotonic_ns)
        validate_grade(verdict)
    return dict(difference=difference, metrics=dict(arms=metrics), coding=verdict)
