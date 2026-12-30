"""Bind GDN placement accounting to sealed worker and handback evidence."""
import native_gdn_oracle as oracle
import native_gdn_plan as ticket
import native_gdn_score as score
import native_parity_result as parity
import native_repair_result as repairs
import native_session_capture as capture
import native_session_result as session


def arm_proof(run, plan, arm, earlier, seals):
    return parity.arm_proof(run, plan, arm, earlier, seals, protocol=ticket, capture=capture)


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
    """Disclose only aggregate grade counts, never individual repair results."""
    grades = decision['coding']
    if grades is None:
        return decision
    return dict(decision, coding=dict(tasks=len(grades), primary=sum(g['primary'] for g in grades),
                                      holdout=sum(g['holdout'] for g in grades),
                                      verified=sum(g['verified'] for g in grades)))
