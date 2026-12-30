"""Read native prefill captures; only the live controller may finalize a grade."""
import json
import os
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
from deep256_campaign_handoff import _Evidence
import native_inputs
import native_parity_result as parity
import native_prefill_plan as ticket
import native_study
import native_study_capture
import run_native_smoke as smoke


def arm_proof(run, plan, arm, earlier, seals):
    return parity.arm_proof(run, plan, arm, earlier, seals, protocol=ticket, capture=native_study_capture)


def _check(run, plan, captured, reference, *, grade):
    records = captured['records']
    arms = tuple(record['arm'] for record in records)
    require(arms and arms == native_inputs.ORDER[:len(arms)], 'incomplete or reordered study arms')
    difference = captured['difference']
    require(difference is not None or arms == native_inputs.ORDER, 'incomplete study comparison')

    def read_arm(run, plan, arm, earlier, seals):
        record, bundle = arm_proof(run, plan, arm, earlier, seals)
        saved = smoke._sealed(run/'comparison'/arm/'capture.json')
        require(guard.digest(record) == guard.digest(saved), 'changed native capture seal')
        return record, bundle

    bundles = parity.read_arms(run, plan, records, read_arm)
    if difference is not None and len(arms) > 1:
        before = {arm: bundles[arm] for arm in arms[:-1]}
        require(native_study.check(plan['diagnostic'], before, plan['bindings'], reference,
                                   grade=False)['difference'] is None, 'continued after first study difference')
    observed = native_study.check(plan['diagnostic'], bundles, plan['bindings'], reference, grade=grade)
    require(guard.digest(observed['difference']) == guard.digest(difference), 'unreproduced study difference')
    return observed


def _gradable(captured, proof):
    host = proof['host']
    return (captured['difference'] is None and proof['restored'] is True and proof['ledger'] == 'completed'
            and host['clean'] is True and not host['observer_warning'] and host['terminal_swap_in'] == 0)


def _decision(plan, captured, proof, observed, coding):
    if _gradable(captured, proof):
        require(type(coding) is dict and coding.keys() == {'checks', 'primary', 'holdout', 'verified'} and
                type(coding['checks']) is int and coding['checks'] == 2 and
                all(type(coding[key]) is bool for key in ('primary', 'holdout', 'verified')) and
                coding['verified'] is (coding['primary'] and coding['holdout']), 'invalid sealed coding verdict')
        outcome = 'equal' if coding['verified'] else 'coding_failure'
    else:
        require(coding is None, 'coding verdict from a rejected study')
        outcome = 'mismatch' if observed['difference'] is not None else 'return_review'
    verdict = dict(outcome=outcome, difference=observed['difference'], coding=coding,
                   metrics=observed['metrics'], timing=False, deployment=False)
    return parity.decision(plan, captured, proof, verdict)


def finalize(run, plan, captured, proof, reference):
    """Called once, after the live controller has verified and sealed stock return."""
    observed = _check(run, plan, captured, reference, grade=_gradable(captured, proof))
    return _decision(plan, captured, proof, observed, observed['coding'])


def replay(run, decision_sha):
    """Recheck a decision by its private file SHA-256 without a live ledger or grader."""
    root = Path(os.environ['INFER_DATA_DIR'])/'qwen4-trial/optimization'
    guard.private(run, root, ticket.ISSUE)
    files = _Evidence(run)
    raw = files.read('diagnostic.json')
    require(files.files['diagnostic.json'] == decision_sha, 'unrecognized study decision seal')
    saved = json.loads(raw)
    plan = files.sealed('plan.json')
    require(saved['plan_sha256'] == guard.digest(plan), 'changed study plan')
    captured = files.sealed('comparison/panel.json')
    attempt = files.sealed('attempt.json')
    proof = parity.handback(run, plan, captured, attempt, protocol=ticket)
    require(saved['proof_sha256'] == guard.digest(proof) == guard.digest(files.sealed('handback.json')),
            'changed study handback')
    observed = _check(run, plan, captured, ticket.reference(plan), grade=False)
    computed = _decision(plan, captured, proof, observed, saved['coding'])
    require(guard.digest(computed) == guard.digest(saved), 'study decision replay mismatch')
    return computed
