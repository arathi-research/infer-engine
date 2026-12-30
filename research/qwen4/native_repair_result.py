"""Post-handback accounting and offline replay for the project-repair panel."""
import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_inputs
import native_parity_result as parity
import native_repair_inputs as inputs
import native_repair_oracle as oracle
import native_repair_plan as ticket
import native_session_capture as capture
import native_session_result as session
import run_native_smoke as smoke


def arm_proof(run, plan, arm, earlier, seals):
    return parity.arm_proof(run, plan, arm, earlier, seals, protocol=ticket, capture=capture)


def observe(plan, records, bundles, reference):
    observed = oracle.check(plan['diagnostic'], bundles, reference, grade=False)
    session._check_intervals(observed, records)
    return observed


def _check(run, plan, captured, reference):
    return session._check_with(run, plan, captured, reference, arm_proof, observe)


def _gradable(captured, proof):
    return (session._gradable(captured, proof) and
            type(proof['host']['terminal_swap_in']) is int)


def _timing(metrics, coding):
    cases = [(i, case) for i, case in enumerate(inputs.CASES) if case is not None]
    grade_by_row = {i: grade for (i, _), grade in zip(cases, coding, strict=True)}
    checks = sum(grade['elapsed_ns'] for grade in coding)
    domains = tuple(dict.fromkeys(case[0] for _, case in cases))
    arms = {}
    for arm in native_inputs.ORDER:
        rows = metrics['arms'][arm]['rows']
        projects = {}
        for domain in domains:
            indices = [i for i, case in cases if case[0] == domain]
            check_ns = sum(grade_by_row[i]['elapsed_ns'] for i in indices)
            elapsed = sum(rows[i]['elapsed_ns'] for i in indices)
            verified = sum(grade_by_row[i]['verified'] for i in indices)
            partitions = {}
            for label, selected in (('cold', indices[:1]), ('warm', indices[1:])):
                cost = sum(rows[i]['elapsed_ns'] + grade_by_row[i]['elapsed_ns'] for i in selected)
                count = sum(grade_by_row[i]['verified'] for i in selected)
                partitions[label] = dict(requests=len(selected), first_ns=sum(rows[i]['first_ns'] for i in selected),
                                         elapsed_ns=sum(rows[i]['elapsed_ns'] for i in selected),
                                         checks_elapsed_ns=sum(grade_by_row[i]['elapsed_ns'] for i in selected),
                                         verified=count, verified_per_hour=3600 * 10**9 * count / cost)
            projects[domain] = dict(elapsed_ns=elapsed, checks_elapsed_ns=check_ns, cost_ns=elapsed + check_ns,
                                    verified=verified, verified_per_hour=3600 * 10**9 * verified / (elapsed + check_ns),
                                    hits=sum(rows[i]['reused'] > 0 for i in indices),
                                    reused_tokens=sum(rows[i]['reused'] for i in indices),
                                    captured_bytes=sum(rows[i]['captured_bytes'] for i in indices),
                                    restored_bytes=sum(rows[i]['restored_bytes'] for i in indices),
                                    peak_cache_bytes=max(rows[i]['cache_bytes'] for i in indices),
                                    cold=partitions['cold'], warm=partitions['warm'])
        elapsed = sum(row['elapsed_ns'] for row in rows)
        verified = sum(grade['verified'] for grade in coding)
        arms[arm] = dict(elapsed_ns=elapsed, checks_elapsed_ns=checks, cost_ns=elapsed + checks,
                         reset_elapsed_ns=rows[inputs.CASES.index(None)]['elapsed_ns'],
                         verified=verified, verified_per_hour=3600 * 10**9 * verified / (elapsed + checks),
                         hits=sum(row['reused'] > 0 for row in rows),
                         reused_tokens=sum(row['reused'] for row in rows),
                         captured_bytes=sum(row['captured_bytes'] for row in rows),
                         restored_bytes=sum(row['restored_bytes'] for row in rows),
                         peak_cache_bytes=max(row['cache_bytes'] for row in rows), projects=projects)
    return dict(checks_elapsed_ns=checks, arms=arms)


def _evaluate(_diagnostic, metrics, coding):
    oracle.validate_grade(coding)
    timing = _timing(metrics, coding)
    if not all(project['verified'] for project in timing['arms']['A1']['projects'].values()):
        return 'coding_failure', timing
    costs = {arm: timing['arms'][arm]['cost_ns'] for arm in native_inputs.ORDER}
    faster = min(costs['A1'], costs['A2'])
    slower = max(costs['A1'], costs['A2'])
    if 10 * slower > 11 * faster:
        return 'noisy', timing
    if all(10 * costs[arm] <= 9 * faster for arm in ('B1', 'B2')):
        return 'lead', timing
    return 'retain', timing


def _decision(plan, captured, proof, observed, coding, *, evaluate=_evaluate):
    metrics = observed['metrics']
    timing = False
    if _gradable(captured, proof):
        outcome, timing = evaluate(plan['diagnostic'], metrics, coding)
    else:
        require(coding is None, 'coding verdict from a rejected session comparison')
        outcome = 'mismatch' if observed['difference'] is not None else 'return_review'
    verdict = dict(outcome=outcome, difference=observed['difference'], coding=coding,
                   metrics=session._summary(metrics), metrics_sha256=guard.digest(metrics), timing=timing,
                   deployment=False)
    return parity.decision(plan, captured, proof, verdict)


def _grade_binding(plan, captured, proof, observed):
    return dict(plan_sha256=guard.digest(plan), panel_sha256=guard.digest(captured),
                proof_sha256=guard.digest(proof), metrics_sha256=guard.digest(observed['metrics']))


def _finalize(run, plan, captured, proof, reference, *, protocol, check, grader, evaluate):
    """Consume the one grading opportunity only after authenticated handback."""
    bundles, observed = check(run, plan, captured, reference)
    coding = None
    if _gradable(captured, proof):
        sealed = smoke._sealed(run/'handback.json')
        attempt = smoke._sealed(run/'attempt.json')
        actual = parity.handback(run, plan, captured, attempt, protocol=protocol)
        require(guard.digest(actual) == guard.digest(proof) == guard.digest(sealed), 'changed session handback')
        binding = _grade_binding(plan, captured, proof, observed)
        # An exclusive pre-grade seal also prevents retry after a partial grader failure.
        smoke._durable(run/'grading-start.json', binding)
        graded = grader.check(plan['diagnostic'], bundles, reference, grade=True)
        require(guard.digest(graded['difference']) == guard.digest(observed['difference']) and
                guard.digest(graded['metrics']) == guard.digest(observed['metrics']), 'session evidence changed at grading')
        coding = graded['coding']
        grader.validate_grade(coding)
        smoke._durable(run/'grading.json', dict(binding, coding=coding))
    return _decision(plan, captured, proof, observed, coding, evaluate=evaluate)


def finalize(run, plan, captured, proof, reference):
    return _finalize(run, plan, captured, proof, reference, protocol=ticket,
                     check=_check, grader=oracle, evaluate=_evaluate)


def public(decision):
    coding = decision['coding']
    if coding is None:
        return decision
    return dict(decision, coding=[{key: value for key, value in row.items() if key != 'elapsed_ns'} for row in coding])


def _replay(run, decision_sha, *, protocol, check, evaluate):
    """Authenticate the sealed panel and grade; never execute a grader."""
    files, saved, plan, captured, proof = session._replay_envelope(run, decision_sha, protocol)
    _, observed = check(run, plan, captured, protocol.reference(plan))
    coding = saved['coding']
    if _gradable(captured, proof):
        binding = _grade_binding(plan, captured, proof, observed)
        require(guard.digest(files.sealed('grading-start.json')) == guard.digest(binding) and
                guard.digest(files.sealed('grading.json')) == guard.digest(dict(binding, coding=coding)),
                'stale or changed grading seal')
    computed = _decision(plan, captured, proof, observed, coding, evaluate=evaluate)
    require(guard.digest(computed) == guard.digest(saved), 'session decision replay mismatch')
    return computed


def replay(run, decision_sha):
    return _replay(run, decision_sha, protocol=ticket, check=_check, evaluate=_evaluate)
