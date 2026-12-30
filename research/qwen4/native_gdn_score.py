"""Integer accounting for the authenticated device-resident checkpoint panel."""

import native_gdn_inputs as inputs
import native_gdn_oracle as oracle
from native_inputs import ORDER


_SAVES = inputs.STARTS
_HITS = tuple(start + offset for start in _SAVES for offset in (1, 2))
_TASK_ROWS = _SAVES + _HITS
_RESETS = (3, 7)
_REVISION = (11, 12)


def evaluate(diagnostic, metrics, coding):
    """Score only observed repair rows; failed checks still incur their full cost."""
    oracle.validate_grade(coding)
    checks = sum(grade['elapsed_ns'] for grade in coding)
    verified = sum(grade['verified'] for grade in coding)
    arms = {}
    for arm in ORDER:
        evidence = metrics['arms'][arm]
        rows = evidence['rows']
        capture = sum(rows[i]['capture_ns'] for i in _SAVES)
        restore = sum(rows[i]['restore_ns'] for i in _HITS)
        reply = sum(rows[i]['elapsed_ns'] for i in _TASK_ROWS)
        arms[arm] = dict(
            elapsed_ns=evidence['elapsed_ns'], capture_ns=capture, restore_ns=restore,
            checkpoint_ns=capture + restore, reply_ns=reply, charged_reply_ns=reply + checks,
            first_ns=sum(rows[i]['first_ns'] for i in _TASK_ROWS),
            all_first_ns=sum(row['first_ns'] for row in rows),
            all_capture_ns=sum(row['capture_ns'] for row in rows),
            all_restore_ns=sum(row['restore_ns'] for row in rows),
            captured_bytes=sum(row['captured_bytes'] for row in rows),
            restored_bytes=sum(row['restored_bytes'] for row in rows),
            gdn_d2d_bytes=sum(row['gdn_d2d_bytes'] for row in rows),
            gdn_status_bytes=sum(row['gdn_status_bytes'] for row in rows),
            peak_cache_bytes=max(row['cache_bytes'] for row in rows),
            peak_gdn_device_bytes=max(row['gdn_device_bytes'] for row in rows),
            reset_elapsed_ns=[rows[i]['elapsed_ns'] for i in _RESETS],
            revision_elapsed_ns=[rows[i]['elapsed_ns'] for i in _REVISION],
        )

    def faster(key):
        return min(arms['A1'][key], arms['A2'][key])

    def stable(key):
        return 10 * max(arms['A1'][key], arms['A2'][key]) <= 11 * faster(key)

    def candidate_at_most(key, numerator, denominator):
        return all(denominator * arms[arm][key] <= numerator * faster(key)
                   for arm in ('B1', 'B2'))

    stable_controls = stable('checkpoint_ns') and stable('charged_reply_ns')
    checkpoint_lead = candidate_at_most('checkpoint_ns', 9, 10)
    placement_lead = (verified >= 2 and stable_controls and checkpoint_lead and
                      candidate_at_most('charged_reply_ns', 103, 100) and
                      candidate_at_most('first_ns', 103, 100))
    end_to_end_lead = placement_lead and candidate_at_most('charged_reply_ns', 95, 100)
    if verified < 2:
        outcome = 'coding_failure'
    elif not stable_controls:
        outcome = 'noisy'
    elif end_to_end_lead:
        outcome = 'lead'
    elif placement_lead:
        outcome = 'placement_lead'
    else:
        outcome = 'retain'
    return outcome, dict(checks_elapsed_ns=checks, verified=verified, arms=arms,
                         stable=stable_controls, checkpoint_lead=checkpoint_lead,
                         placement_lead=placement_lead, end_to_end_lead=end_to_end_lead)
