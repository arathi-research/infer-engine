"""Recompute the counterexample diagnosis. No checker, timing or release grant."""
import deep256_campaign_guard as guard
import native_first_result as first
import native_parity_result as parity
import native_release_oracle as oracle
import native_release_plan as ticket
import native_session_result as session


def arm_proof(run, plan, arm, earlier, seals):
    return first._fixed_arm_proof(run, plan, arm, earlier, seals, ticket)


def observe(plan, records, bundles, reference):
    observed = oracle.check(plan, bundles, reference)
    session._check_intervals(observed, records)
    return observed


def finalize(run, plan, captured, proof, reference):
    _, observed = session._check_with(run, plan, captured, reference, arm_proof, observe)
    valid = session._gradable(captured, proof)
    if valid:
        outcome = 'placement_sensitive'
    else:
        outcome = 'inconclusive' if observed['difference'] else 'return_review'
    verdict = dict(outcome=outcome, difference=observed['difference'], cases=observed['cases'] if valid else [],
                   metrics_sha256=guard.digest(observed['metrics']), coding=None, timing=False, deployment=False)
    return parity.decision(plan, captured, proof, verdict)


def replay(run, decision_sha):
    _, saved, plan, captured, proof = session._replay_envelope(run, decision_sha, ticket)
    computed = finalize(run, plan, captured, proof, ticket.reference(plan))
    guard.require(guard.digest(computed) == guard.digest(saved), 'probe decision replay mismatch')
    return computed


def public(decision):
    return {k: decision[k] for k in ('outcome', 'difference', 'cases', 'arms', 'host', 'plan_sha256',
                                    'proof_sha256', 'metrics_sha256', 'interruption', 'restored',
                                    'coding', 'timing', 'deployment')}
