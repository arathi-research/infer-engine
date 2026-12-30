"""Qualify distinct repairs only after exact prefix checks and a clean handback."""
import native_first_result as first
import native_gdn_result as gdn
import native_qualify_oracle as oracle
import native_qualify_plan as ticket
import native_qualify_score as score
import native_repair_result as repairs
import native_session_result as session


def arm_proof(run, plan, arm, earlier, seals):
    return first._fixed_arm_proof(run, plan, arm, earlier, seals, ticket)


def observe(plan, records, bundles, reference):
    observed = oracle.check(plan['diagnostic'], bundles, reference, grade=False)
    session._check_intervals(observed, records)
    return observed


def _check(run, plan, captured, reference):
    return session._check_with(run, plan, captured, reference, arm_proof, observe)


def finalize(run, plan, captured, proof, reference):
    return repairs._finalize(run, plan, captured, proof, reference, protocol=ticket,
                             check=_check, grader=oracle, evaluate=score.evaluate)


def replay(run, decision_sha):
    return repairs._replay(run, decision_sha, protocol=ticket, check=_check, evaluate=score.evaluate)


def public(decision):
    return gdn.public(decision)
