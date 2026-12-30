"""Bind first-prediction accounting to sealed panel and handback evidence."""
import hashlib
import json

import native_boundary as boundary
import native_first_oracle as oracle
import native_first_plan as ticket
import native_first_score as score
import native_gdn_result as gdn
import native_parity_result as parity
import native_repair_result as repairs
import native_session_capture as capture
import native_session_result as session


def _placement(data, arm, nrows=ticket.NROWS):
    """Match the actual allocation fences, not just the requested slot count."""
    mib = 1 << 20
    slots = 4096 if arm[0] == 'A' else 8192
    phases = ['plan', 'after_experts', 'after_verifier'] + ['request_fence'] * nrows
    readings = [json.loads(line[10:], object_pairs_hook=boundary._pairs)
                for line in data.splitlines() if line.startswith(b'placement ')]
    if [r['phase'] for r in readings] != phases:
        raise ValueError('incomplete placement fences')
    # The initial reading already pays for the session. Charge only outstanding
    # allocations: the slab, one CUDA page for its map, verifier and lazy graphs.
    slab = slots * 1_703_936
    target = 2048 * mib
    graphs, verifier = 512 * mib, 88 * mib
    outstanding = {'plan': slab + 2 * mib + verifier + graphs, 'after_experts': verifier + graphs,
                   'after_verifier': graphs, 'request_fence': 0}
    projected = readings[0]['device_free'] - outstanding['plan']
    for r in readings:
        if (any(type(r[k]) is not int for k in ('slots', 'stride', 'cache_bytes', 'device_free',
                'device_required', 'device_floor', 'device_target', 'host_free', 'host_required',
                'graph_bytes', 'prefill_bytes', 'verifier_bytes', 'planned_device_free')) or
                r['slots'] != slots or r['stride'] != 1_703_936 or r['cache_bytes'] != slab or
                r['device_floor'] != 1536 * mib or r['device_target'] != target or
                r['graph_bytes'] != graphs or r['prefill_bytes'] != 0 or r['verifier_bytes'] != verifier or
                r['planned_device_free'] != projected or projected < target or
                not r['device_free'] >= r['device_required'] == target + outstanding[r['phase']] or
                not r['host_free'] >= r['host_required'] >= 8192 * mib or
                r['hard_floor_met'] is not True or r['acceptable'] is not True):
            raise ValueError('invalid fixed placement or memory reserve')


def arm_proof(run, plan, arm, earlier, seals):
    return _fixed_arm_proof(run, plan, arm, earlier, seals, ticket)


def _fixed_arm_proof(run, plan, arm, earlier, seals, protocol):
    record, bundle = parity.arm_proof(run, plan, arm, earlier, seals, protocol=protocol, capture=capture)
    data = (run/'comparison'/arm/'stderr.log').read_bytes()
    if hashlib.sha256(data).hexdigest() != record['files']['stderr.log']:
        raise ValueError('changed placement receipt')
    _placement(data, arm, protocol.NROWS)
    return record, bundle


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
