"""Non-timing accounting for a restored, paging-rejected revision window."""
import os
from pathlib import Path
import re

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_campaign_revision as study
import deep256_cta_evidence as cta
import deep256_engine_ticket as lease
import deep256_isolation as isolation
from deep256_isolation import handoff
from deep256_panel import need
import deep256_revision_evidence as audit
import deep256_revision_panel as panel


def _reservation(plan, grant, start, finish, *, run, journal, recorded_journal, plan_sha256, witness):
    issue, track = study.build.ISSUE, study.build.TRACK
    cap = guard.limit(track)
    boot = grant['boot']
    need(issue == 113 and track == guard.REVISION and cap == 780 and
         guard._time(start['at']) and guard._time(finish['at']) and guard._time(grant['at']),
         'invalid revision reservation')
    elapsed = finish['at'] - start['at']
    need(plan['run'] == str(run) and recorded_journal == journal and start == witness and
         guard.digest(plan) == plan_sha256 and
         down._exact(start, dict(event='reserve', issue=issue, track=track, boot=boot, at=start['at'],
                                 prev=guard.digest(grant), seconds=cap, plan=plan_sha256)) and
         grant['at'] <= start['at'] <= grant['at'] + guard.LIFETIME - cap and
         down._exact(finish, dict(event='finish', issue=issue, track=track, boot=boot,
                                  prev=guard.digest(start), at=finish['at'], elapsed=elapsed,
                                  outcome='rejected', restored=True)) and 0 < elapsed <= cap,
         'incomplete or different rejected reservation')
    return elapsed


def _pollers(receipt, finish):
    need(isinstance(receipt, dict) and set(receipt) == {'before', 'after', 'resumed'} and
         guard._time(receipt['resumed']) and receipt['resumed'] >= finish and
         all(isinstance(receipt[k], dict) and set(receipt[k]) == set(isolation.POLLERS)
             for k in ('before', 'after')), 'invalid collector return receipt')
    for name in isolation.POLLERS:
        before, after = (handoff._owner(receipt[k][name]) for k in ('before', 'after'))
        need(before['unit'] == after['unit'] == name and before['group'] == after['group'] and
             before['invocation'] != after['invocation'], 'unverified collector return')


class _DiagnosticSamples:
    def __init__(self, host):
        self.host = host

    def sample(self, row, *, gap=None):
        # Only the rejected bracket's worker observations may use this policy.
        self.host.sample(row, late=True, gap=gap)


def diagnostic(source: Path, *, journal_sha256, plan_sha256):
    need(isinstance(source, Path) and all(isinstance(value, str) and
         re.fullmatch(r'[0-9a-f]{64}', value) for value in (journal_sha256, plan_sha256)),
         'invalid diagnostic identity')
    grant = lease.permit(source, study.build)
    evidence = handoff._Evidence(source)
    plan = evidence.sealed('plan.json')
    study.verify(plan)
    track = study.build.TRACK
    start, finish = evidence.rows(track + '.jsonl')
    elapsed = _reservation(plan, grant, start, finish, run=source, journal=journal_sha256,
                           recorded_journal=evidence.files[track + '.jsonl'], plan_sha256=plan_sha256,
                           witness=evidence.sealed(track + '.json'))
    need(not os.path.lexists(source/'decision.json') and
         not os.path.lexists(source/'comparison'/'pollers.json'), 'unexpected normal decision or pause receipt')
    _pollers(evidence.sealed('comparison/pollers-return.json'), finish['at'])
    before, after = handoff._restored(evidence, grant['boot'])
    need(before == plan['predecessor'] and guard._time(evidence.sealed('comparison/router-closed.json')['at']),
         'stock or listener handoff drift')
    paging = evidence.sealed('comparison/paging.json')
    host = handoff._Host(paging, grant['boot'], elapsed, clean=False)
    handoff._stock_release(evidence, before, host)
    owners = {before['invocation'], after['invocation']}
    need(tuple(panel.ORDER) == ('S1', 'S2') and
         {p.name for p in (source/'comparison').iterdir() if p.is_dir()} == set(panel.ORDER),
         'incomplete or unexpected revision workers')
    arms, audits = {}, {}
    for label in panel.ORDER:
        saved, text, proof = cta.released(evidence, plan, label, study.arm_digest,
                                          _DiagnosticSamples(host), owners, panel.rows)
        arms[label] = saved
        audits[label] = dict(native=audit.native(text, panel.rows(saved)), resources=proof['resources'])
    need(len({row['native']['expert_slots'] for row in audits.values()}) == 1,
         'expert capacity changed')
    from deep256_revision_counts import diagnostics
    from deep256_revision_phases import analyze
    counts = diagnostics(arms, plan['spec']['bindings'], plan['cases'])
    phase_path = source/'phase-fences.jsonl'
    if os.path.lexists(phase_path):
        evidence.read('phase-fences.jsonl', 0o600)
    phases = analyze(source)
    return dict(counts=counts, phases=phases, evidence=audits,
                paging=dict(swap_in_pages=paging['swap_in_pages'], swap_out_pages=paging['swap_out_pages'],
                            warning_intervals=paging['warning_intervals'],
                            peak_window_bytes=paging['peak_window_bytes'],
                            peak_interval_bytes=paging['peak_interval_bytes']),
                evidence_sha256=guard.digest(evidence.files))
