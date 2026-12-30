"""Validate the frozen distinct-repair panel on both host cache placements."""

from time import monotonic_ns

import native_coding as coding
import native_first_oracle as first
import native_gdn_oracle as gdn
import native_inputs as native
import native_qualify_inputs as inputs
import native_repair_oracle as repair


_OUTPUT_SHA = '60b52da4ea5ea64d6c52e7adf1d2b3f5ebaf34c37fef8b3f0be698a0e33bc30a'


def _read(arm, bundle, diagnostic, reference):
    control_difference = None

    def control(row, ordinal, rows, marker):
        nonlocal control_difference
        if control_difference is not None:
            return
        if row['finish_reason'] != 'stop':
            field = 'finish_reason'
        else:
            try:
                repair._control(row, ordinal, rows, marker)
            except ValueError:
                field = 'repair_control'
            else:
                return
        # A well-formed alternate reply is an output mismatch, not malformed
        # evidence. Keep only the location; do not expose its text or IDs.
        control_difference = dict(left='reference', right=arm, request=ordinal, field=field)

    evidence, metrics = gdn._read_panel(
        arm, bundle, diagnostic, reference, device=False, first=first._profiler(arm, diagnostic),
        captures=repair._CAPTURE, hits=repair._HITS, revision_miss=None, control=control)
    return evidence, metrics, control_difference


def validate_grade(verdict):
    """Validate the sealed repair grades in the original order, without regrading."""
    repair.validate_grade(verdict)


def check(diagnostic, bundles, reference, *, grade=False):
    """Check every complete arm in an ordered prefix; grade only a full exact panel."""
    arms = repair._inventory(bundles, grade)
    inputs.check_plan(diagnostic, reference)
    evidence, metrics = {}, {}
    control_difference = None
    for arm, bundle in bundles.items():
        evidence[arm], metrics[arm], control = _read(arm, bundle, diagnostic, reference)
        first._check_host_charge(arm, metrics, repair._CAPTURE)
        control_difference = control_difference or control
    difference = (repair._compare(evidence) or control_difference or
                  gdn._output_difference(evidence, _OUTPUT_SHA) or first._work_difference(evidence))
    verdict = None
    if grade:
        if arms != native.ORDER or difference is not None or type(reference) is not coding.Reference:
            raise ValueError('qualification grading requires a full exact comparison and authentic tokenizer')
        verdict = repair._grade(evidence, [(i, case) for i, case in enumerate(inputs.CASES)
                                           if case is not None], monotonic_ns)
        validate_grade(verdict)
    return dict(difference=difference, metrics=dict(arms=metrics), coding=verdict)
