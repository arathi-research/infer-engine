"""Verify native session evidence; seal one post-return grade and never repeat it."""
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_inputs
import native_parity_result as parity
import native_session_capture as capture
import native_session_oracle as oracle
import native_session_plan as ticket
import run_native_smoke as smoke


def arm_proof(run, plan, arm, earlier, seals):
    return parity.arm_proof(run, plan, arm, earlier, seals, protocol=ticket, capture=capture)


def _check_intervals(observed, records):
    for record in records:
        elapsed = observed['metrics']['arms'][record['arm']]['elapsed_ns']
        interval = record['proof']['load_and_generate_s']
        # Every request timer ran after the G grant and finished before D.
        if not (type(elapsed) is int and elapsed > 0 and type(interval) in (int, float)
                and isfinite(interval) and elapsed <= interval * 1_000_000_000):
            raise ValueError('session timers exceed the authenticated worker interval')


def observe(plan, records, bundles, reference):
    observed = oracle.check(plan['diagnostic'], bundles, reference, grade=False)
    _check_intervals(observed, records)
    return observed


def _check_with(run, plan, captured, reference, arm_proof, observe, *, order=native_inputs.ORDER):
    records = captured['records']
    arms = tuple(record['arm'] for record in records)
    require(arms and arms == order[:len(arms)], 'missing or reordered session arms')
    difference = captured['difference']
    require(difference is not None or arms == order, 'incomplete session comparison')

    def read_arm(run, plan, arm, earlier, seals):
        record, bundle = arm_proof(run, plan, arm, earlier, seals)
        saved = smoke._sealed(run/'comparison'/arm/'capture.json')
        require(guard.digest(record) == guard.digest(saved), 'changed native session capture seal')
        return record, bundle

    bundles = parity.read_arms(run, plan, records, read_arm)
    if difference is not None and len(arms) > 1:
        before = {arm: bundles[arm] for arm in arms[:-1]}
        require(observe(plan, records[:-1], before, reference)['difference'] is None,
                'continued after first session difference')
    observed = observe(plan, records, bundles, reference)
    require(guard.digest(observed['difference']) == guard.digest(difference), 'unreproduced session difference')
    return bundles, observed


def _check(run, plan, captured, reference):
    return _check_with(run, plan, captured, reference, arm_proof, observe)


def _gradable(captured, proof):
    host = proof['host']
    return (len(captured['records']) == len(native_inputs.ORDER) and captured['difference'] is None
            and proof['restored'] is True and proof['ledger'] == 'completed'
            and host['clean'] is True and host['observer_warning'] is False and host['terminal_swap_in'] == 0)


def _summary(metrics):
    summary = {}
    for mode in ('A', 'B'):
        arms = [arm['rows'] for name, arm in metrics['arms'].items() if name[0] == mode]
        if arms:
            rows = [row for arm in arms for row in arm]
            summary[mode] = dict(runs=len(arms), requests=len(rows), hits=sum(row['reused'] > 0 for row in rows),
                                 reused_tokens=sum(row['reused'] for row in rows),
                                 captured_bytes=sum(row['captured_bytes'] for row in rows),
                                 restored_bytes=sum(row['restored_bytes'] for row in rows),
                                 peak_cache_bytes=max(row['cache_bytes'] for row in rows))
    return summary


def _timing(metrics, coding):
    rates = oracle.verified_rates(metrics, coding)
    modes = {}
    for mode in ('A', 'B'):
        arms = [arm for arm in native_inputs.ORDER if arm[0] == mode]
        matched = {}
        # A repeats the cold split; only B's repeat can reuse the saved repair cut.
        for idx, label, rate in ((10, 'first_repair', 'cold'), (11, 'repeat_repair', 'warm')):
            rows = [metrics['arms'][arm]['rows'][idx] for arm in arms]
            matched[label] = dict(samples=len(rows), median_first_ns=median(row['first_ns'] for row in rows),
                                  median_elapsed_ns=median(row['elapsed_ns'] for row in rows),
                                  median_verified_per_hour=median(rates[arm][rate] for arm in arms))
        modes[mode] = matched
    return dict(checks_elapsed_ns=coding['elapsed_ns'], **modes)


def _decision(plan, captured, proof, observed, coding):
    metrics = observed['metrics']
    timing = False
    if _gradable(captured, proof):
        oracle.validate_grade(coding)
        outcome = 'equal' if coding['verified'] else 'coding_failure'
        if coding['verified']:
            timing = _timing(metrics, coding)
    else:
        require(coding is None, 'coding verdict from a rejected session comparison')
        outcome = 'mismatch' if observed['difference'] is not None else 'return_review'
    verdict = dict(outcome=outcome, difference=observed['difference'], coding=coding,
                   metrics=_summary(metrics), metrics_sha256=guard.digest(metrics), timing=timing, deployment=False)
    return parity.decision(plan, captured, proof, verdict)


def finalize(run, plan, captured, proof, reference):
    """Called once, after the live controller has authenticated and sealed stock return."""
    bundles, observed = _check(run, plan, captured, reference)
    coding = None
    if _gradable(captured, proof):
        require(guard.digest(smoke._sealed(run/'handback.json')) == guard.digest(proof), 'changed session handback')
        graded = oracle.check(plan['diagnostic'], bundles, reference, grade=True)
        require(guard.digest(graded['difference']) == guard.digest(observed['difference']) and
                guard.digest(graded['metrics']) == guard.digest(observed['metrics']), 'session evidence changed at grading')
        coding = graded['coding']
    return _decision(plan, captured, proof, observed, coding)


def public(decision):
    """Omit raw check cost on failure; successful cost is part of the aggregate timing."""
    coding = decision['coding']
    if coding is None:
        return decision
    return dict(decision, coding={key: value for key, value in coding.items() if key != 'elapsed_ns'})


def _replay_envelope(run, decision_sha, protocol):
    root = Path(os.environ['INFER_DATA_DIR'])/'qwen4-trial/optimization'
    guard.private(run, root, protocol.ISSUE)
    files = parity.handoff._Evidence(run)
    raw = files.read('diagnostic.json')
    require(files.files['diagnostic.json'] == decision_sha, 'unrecognized session decision seal')
    saved = json.loads(raw)
    plan = files.sealed('plan.json')
    require(saved['plan_sha256'] == guard.digest(plan), 'changed session plan')
    captured = files.sealed('comparison/panel.json')
    attempt = files.sealed('attempt.json')
    proof = parity.handback(run, plan, captured, attempt, protocol=protocol)
    require(saved['proof_sha256'] == guard.digest(proof) == guard.digest(files.sealed('handback.json')),
            'changed session handback')
    return files, saved, plan, captured, proof


def replay(run, decision_sha):
    """Re-authenticate recorded arms and stock handback, without a new grant or grade."""
    _, saved, plan, captured, proof = _replay_envelope(run, decision_sha, ticket)
    _, observed = _check(run, plan, captured, ticket.reference(plan))
    computed = _decision(plan, captured, proof, observed, saved['coding'])
    require(guard.digest(computed) == guard.digest(saved), 'session decision replay mismatch')
    return computed
