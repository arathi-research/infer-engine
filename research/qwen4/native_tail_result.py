"""Join observations across two authenticated windows; no shared timing claim."""
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_first_result as first
import native_parity_result as parity
import native_release_oracle as oracle
import native_session_result as session
import native_tail_plan as ticket


def arm_proof(run, plan, arm, earlier, seals):
    return first._fixed_arm_proof(run, plan, arm, earlier, seals, ticket)


def observe(plan, records, bundles, reference):
    previous, saved, control = ticket.control(Path(plan['source']))
    returned = session.smoke._sealed(Path(plan['source'])/'recovery/verified.json')
    require(previous['boot'] == plan['boot'] and previous['cfg'] == plan['cfg'] and
            plan['predecessor'] == returned['owner'] and plan['router'] == returned['router'],
            'not the original control handback')
    require(tuple(bundles) == guard.PROBE_TAIL[:len(records)] and records and
            all(saved['proof']['last'] < r['proof']['first'] and
                all(saved['proof'][k] != r['proof'][k] for k in ('invocation', 'unit')) for r in records),
            'overlapping, repeated or out-of-order probe')
    observed = oracle.check(plan, {'A1': control, **bundles}, reference)
    session._check_intervals(observed, [saved, *records])
    return observed


def finalize(run, plan, captured, proof, reference):
    _, observed = session._check_with(run, plan, captured, reference, arm_proof, observe, order=guard.PROBE_TAIL)
    host = proof['host']
    clean = proof['restored'] is True and host['clean'] is True and not host['observer_warning'] and not host['terminal_swap_in']
    outcome = 'inconclusive' if observed['difference'] else 'placement_sensitive'
    if not clean:
        outcome = 'return_review'
    if outcome == 'placement_sensitive':
        require(proof['ledger'] == 'completed' and len(observed['cases']) == len(ticket.inputs.CASES),
                'incomplete placement comparison')
    verdict = dict(outcome=outcome, difference=observed['difference'], prefix_sha256=ticket.PREFIX_SHA,
                   cases=observed['cases'] if outcome == 'placement_sensitive' else [],
                   metrics_sha256=guard.digest(observed['metrics']), coding=None, timing=False, deployment=False)
    return parity.decision(plan, captured, proof, verdict)


def replay(run, decision_sha):
    _, saved, plan, captured, proof = session._replay_envelope(run, decision_sha, ticket)
    computed = finalize(run, plan, captured, proof, ticket.reference(plan))
    require(guard.digest(computed) == guard.digest(saved), 'continuation decision replay mismatch')
    return computed


def public(decision):
    return decision
