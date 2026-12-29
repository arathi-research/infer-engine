"""Read a complete new bracket after handback; a stopped ticket can yield counts only."""
import os

import deep256_arena_stop as stop
import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_cta_evidence as cta
import deep256_dual_build as admission
import deep256_dual_window as window
import deep256_engine_ticket as lease
from deep256_isolation import handoff
from deep256_panel import need
import deep256_reclaim_edges as edges
import deep256_revision_diagnostic as diagnostic


def _unsafe(grant, plan, start, finish, witness):
    issue, track, boot = grant['issue'], grant['track'], grant['boot']
    cap = guard.limit(track)
    a, b = start['at'], finish['at']
    need(track in guard.RECLAIM_TRACKS and cap == grant['seconds'] == 900 and
         all(guard._time(t) for t in (a, b, grant['at'])) and grant['at'] <= a <= grant['at']+guard.LIFETIME-cap
         and 0 < b-a <= cap and down._exact(witness, start) and
         down._exact(start, dict(event='reserve', issue=issue, track=track, boot=boot, at=a,
                                 prev=guard.digest(grant), seconds=cap, plan=guard.digest(plan))) and
         down._exact(finish, dict(event='finish', issue=issue, track=track, boot=boot, at=b,
                                  prev=guard.digest(start), elapsed=b-a, outcome='unsafe', restored=True)),
         'unverified stopped reservation')


def read(source, study, *, journal_sha256, plan_sha256, workers=False):
    track = study.build.TRACK
    need(track in guard.RECLAIM_TRACKS, 'not a reclaim bracket')
    evidence = stop._Snapshot(source, workers)
    start, finish = evidence.rows(track+'.jsonl')
    need(evidence.files[track+'.jsonl'] == journal_sha256, 'wrong bracket journal')
    if finish['outcome'] == 'completed':
        return window.read(source, study, journal_sha256=journal_sha256, plan_sha256=plan_sha256, workers=workers)

    grant = lease.permit(source, study.build)
    plan, boot = evidence.sealed('plan.json'), grant['boot']
    need(guard.digest(plan) == plan_sha256 and plan['run'] == str(source), 'wrong stopped plan')
    study.verify(plan)
    paging = evidence.sealed('comparison/paging.json')
    if finish['outcome'] == 'unsafe':
        _unsafe(grant, plan, start, finish, evidence.sealed(track+'.json'))
        host = stop._Outbound(paging, boot, finish['elapsed'])
    else:
        admission.reservation(evidence, plan, grant, outcome='rejected')
        host = diagnostic._DiagnosticSamples(handoff._Host(paging, boot, finish['elapsed']))
    need(not os.path.lexists(source/'decision.json') and not os.path.lexists(source/'comparison/pollers.json') and
         {p.name for p in (source/'comparison').iterdir() if p.is_dir()} == set(study.ORDER),
         'unexpected decision, poller or incomplete arm roster')
    diagnostic._pollers(evidence.sealed('comparison/pollers-return.json'), finish['at'])
    before, after = handoff._restored(evidence, boot)
    need(before == plan['predecessor'] and guard._time(evidence.sealed('comparison/router-closed.json')['at']),
         'different stock owner or listener')
    handoff._stock_release(evidence, before, host)
    owners = {before['invocation'], after['invocation']}
    arms, audits = {}, {}
    for key in study.ORDER:
        saved, text, proof, peak = cta._receipts(evidence, plan, key, study.arm_digest, host, owners, study.rows)
        prefix = 'comparison/'+key+'/'
        need(type(peak) is int and peak == evidence.peaks[prefix+'resources.jsonl'], 'arm host peak changed')
        arms[key] = saved
        audits[key] = dict(native=study.native(text, study.rows(saved), key), **proof)
        if workers:
            audits[key]['worker'] = evidence.charges[prefix+'worker.jsonl']
    evidence.read('phase-fences.jsonl', 0o600)
    observation = edges.check(evidence.rows('reclaim.jsonl'), study.ORDER, boot, paging)
    result = study.evaluate(arms, audits, plan, clean=False)
    need(not result['passed'] and not result['timing'], 'stopped bracket cannot be timed')
    for item in audits.values():
        del item['startup_s']
    result.update(kernel=observation, evidence={k: dict(resources=v['resources'], native=v['native'])
                                               for k, v in audits.items()},
                  paging={k: paging[k] for k in ('swap_in_pages', 'swap_out_pages', 'warning_intervals',
                                                'peak_window_bytes', 'peak_interval_bytes')})
    return result, arms, audits, plan, guard.digest(evidence.files)
