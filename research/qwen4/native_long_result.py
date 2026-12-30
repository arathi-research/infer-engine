"""Score explicit input lengths and continuation separately; never grade or promote."""
import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_long_inputs as fixture
import native_long_oracle as oracle
import native_long_plan as ticket
import native_parity_result as parity
import native_session_capture as capture
import native_session_result as session


def arm_proof(run, plan, arm, earlier, seals):
    return parity.arm_proof(run, plan, arm, earlier, seals, protocol=ticket, capture=capture)


def observe(plan, records, bundles, reference):
    require(tuple(bundles) == ('A1',), 'wrong retention process inventory')
    observed = oracle.check(plan['diagnostic'], bundles['A1'], reference)
    session._check_intervals(observed, records)
    return observed


def _summary(metrics):
    panel = metrics['arms']['A1']
    rows = panel['rows']

    def passed(row):
        return row['correct'] and row['terminal']

    lengths = []
    for i in fixture.LONG_ROWS:
        prompt, followup = rows[i:i+2]
        lengths.append(dict(input_tokens=prompt['prompt_tokens'], retrieval=passed(prompt),
                            continuation=passed(followup), committed=followup['committed']))
    controls = [i for i in range(len(rows)) if i not in fixture.LONG_ROWS and i not in fixture.APPEND_ROWS]
    return dict(lengths=lengths, prefill_tokens=panel['prefill_tokens'],
                controls=sum(passed(rows[i]) for i in controls), control_count=len(controls),
                reused_tokens=sum(row['reused'] for row in rows),
                hits=sum(row['reused'] > 0 for row in rows),
                incorrect=[i for i, row in enumerate(rows) if not row['correct']],
                wrong_terminal=[i for i, row in enumerate(rows) if not row['terminal']])


def _decision(run, plan, captured, proof, reference):
    _, observed = session._check_with(run, plan, captured, reference, arm_proof, observe, order=('A1',))
    host = proof['host']
    clean = (proof['restored'] is True and host['clean'] is True and host['observer_warning'] is False
             and host['terminal_swap_in'] == 0)
    if not clean:
        outcome = 'return_review'
    elif observed['difference'] is not None:
        outcome = 'mismatch'
    else:
        require(proof['ledger'] == 'completed', 'unverified retention window')
        outcome = 'retained'
    metrics = observed['metrics']
    return parity.decision(plan, captured, proof, dict(outcome=outcome, difference=observed['difference'],
                           metrics=_summary(metrics), metrics_sha256=guard.digest(metrics),
                           coding=None, timing=False, deployment=False))


def finalize(run, plan, captured, proof, reference):
    return _decision(run, plan, captured, proof, reference)


def public(decision):
    return decision


def replay(run, decision_sha):
    _, saved, plan, captured, proof = session._replay_envelope(run, decision_sha, ticket)
    computed = _decision(run, plan, captured, proof, ticket.reference(plan))
    require(guard.digest(computed) == guard.digest(saved), 'retention decision replay mismatch')
    return computed
