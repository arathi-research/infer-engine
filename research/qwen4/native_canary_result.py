"""Replay worker and client transcripts. Never infer an API pass from model text alone."""
import os

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_canary_cases as api
import native_canary_plan as ticket
import native_canary_projects as projects
import native_parity_result as parity
import native_repair_oracle as repairs
from native_repair_result import _grade_binding, public
import native_session_capture as capture
import native_session_result as session
import native_worker
import run_native_smoke as smoke

# Ordinal, domain, name and both verdicts from the independent 4,096 control
# (#213). Exclude measured grader time, not failed repairs.
_GRADE_SHA = 'c5d188d0a50a16a2c5ce75b32b9e923d823bc602ac238ce6a6f073b88b6a3a23'


def arm_proof(run, plan, arm, earlier, seals):
    return parity.arm_proof(run, plan, arm, earlier, seals, protocol=ticket, capture=capture)


def observe(plan, records, bundles, reference):
    require(tuple(bundles) == ('A1',) and [r['arm'] for r in records] == ['A1'], 'wrong canary inventory')
    rows = plan['diagnostic']['requests']['A']
    replies = native_worker._rows(bundles['A1']['output'], ticket.NROWS)
    services = api.check(rows[:api.NROWS], replies[:api.NROWS], reference)
    coding = projects.check(rows[api.NROWS:], replies[api.NROWS:], reference)
    difference = None
    for group, result in (('api', services), ('projects', coding)):
        if result['difference']:
            difference = dict(group=group, **result['difference'])
            break
    if difference is None:
        identities = set()
        for i, record in enumerate(replies):
            data = record['data']
            if data is None or record['trace'] is None:
                continue
            ident = (data[0] if type(data) is list else data)['id']
            if ident in identities:
                difference = dict(group='wire', request=i, field='response_identity')
                break
            identities.add(ident)
    return dict(difference=difference, metrics=dict(api=services['metrics'], projects=coding['metrics']),
                project_records=replies[api.NROWS:])


def _check(run, plan, captured, reference):
    _, observed = session._check_with(run, plan, captured, reference, arm_proof, observe, order=('A1',))
    return observed


def _clean(proof):
    host = proof['host']
    return (proof['restored'] is True and host['clean'] is True and host['observer_warning'] is False
            and host['terminal_swap_in'] == 0)


def _gradable(observed, proof):
    # Only independently authenticated, unedited project turns are eligible.
    # A transport/control error in those turns precludes a grade. A difference
    # in the generated IDs does not replace the original answer before grading.
    panel = observed['metrics']['projects']
    problem = observed['difference']
    return (_clean(proof) and panel['checked'] == projects.NROWS and 'changed' in panel and
            (problem is None or problem['group'] != 'wire'))


def _decision(plan, captured, proof, observed, grades):
    require(_gradable(observed, proof) is (grades is not None), 'unexpected or missing canary grades')
    if grades is not None:
        repairs.validate_grade(grades)
    metrics = observed['metrics']
    if not _clean(proof):
        outcome = 'return_review'
    elif observed['difference']:
        outcome = 'mismatch'
    else:
        require(proof['ledger'] == 'completed' and grades is not None and
                metrics['api']['matched_requests'] == api.NROWS, 'incomplete API qualification')
        matched = guard.digest(public(dict(coding=grades))['coding']) == _GRADE_SHA
        outcome = 'reference_match' if matched else 'grade_drift'
    return parity.decision(plan, captured, proof, dict(outcome=outcome, difference=observed['difference'],
                           metrics=metrics, metrics_sha256=guard.digest(metrics), coding=grades,
                           timing=False, deployment=False))


def finalize(run, plan, captured, proof, reference):
    observed = _check(run, plan, captured, reference)
    grades = None
    if _gradable(observed, proof):
        actual = parity.handback(run, plan, captured, smoke._sealed(run/'attempt.json'), protocol=ticket)
        require(guard.digest(proof) == guard.digest(actual) == guard.digest(smoke._sealed(run/'handback.json')),
                'unverified canary recovery')
        binding = _grade_binding(plan, captured, proof, observed)
        smoke._durable(run/'grading-start.json', binding)
        grades = projects.grade(observed['project_records'], reference)
        smoke._durable(run/'grading.json', dict(binding, coding=grades))
    return _decision(plan, captured, proof, observed, grades)


def replay(run, decision_sha):
    files, saved, plan, captured, proof = session._replay_envelope(run, decision_sha, ticket)
    observed = _check(run, plan, captured, ticket.reference(plan))
    grades = saved['coding']
    if _gradable(observed, proof):
        binding = _grade_binding(plan, captured, proof, observed)
        require(guard.digest(files.sealed('grading-start.json')) == guard.digest(binding) and
                guard.digest(files.sealed('grading.json')) == guard.digest(dict(binding, coding=grades)),
                'changed canary grading receipt')
    else:
        require(not any(os.path.lexists(run/name) for name in ('grading-start.json', 'grading.json')),
                'unexpected project checks after an unverified panel')
    computed = _decision(plan, captured, proof, observed, grades)
    require(guard.digest(computed) == guard.digest(saved), 'canary decision replay mismatch')
    return computed
