"""Read-only census of the spent, unsafe public 138 ticket. Never a qualification path."""
import os

import deep256_campaign_arena as arena
import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_cta_evidence as cta
import deep256_engine_ticket as lease
from deep256_isolation import handoff
from deep256_panel import need
import deep256_revision_diagnostic as diagnostic
import deep256_revision_phases as phases

PLAN = '57a9b38c5032873bc6c308f420380dcda0967d163395a08bda87005dfe3c171a'
JOURNAL = 'c9dc1b5503672ef775862b0e0cedcc93a0bd66a37b4971149e2ba02a4dee60a6'
EVIDENCE = '30aa90e21d4d42177734b6cc5bfc2fa1f34774df90ce5cb018608c44072570b8'


def _stop(start, finish, grant, witness, plan):
    issue, track, boot = grant['issue'], grant['track'], grant['boot']
    cap = guard.limit(track)
    a, b = start['at'], finish['at']
    need(issue == 138 and track == guard.ARENA and grant['seconds'] == cap == 900 and
         all(guard._time(t) for t in (a, b, grant['at'])) and grant['at'] <= a <= grant['at'] + guard.LIFETIME - cap and
         0 < b-a <= cap and down._exact(start, witness) and
         down._exact(start, dict(event='reserve', issue=issue, track=track, boot=boot, at=a,
                                 prev=guard.digest(grant), seconds=cap, plan=plan)) and
         down._exact(finish, dict(event='finish', issue=issue, track=track, boot=boot, at=b,
                                  prev=guard.digest(start), elapsed=b-a, outcome='unsafe', restored=True)),
         'not the restored unsafe arena reservation')


class _Outbound:
    """Reconcile observed counters without treating a host write as an inbound warning."""
    def __init__(self, row, boot, elapsed):
        base, last = row['baseline'], row['last']
        paging = handoff.paging
        need(row['policy_id'] == paging.POLICY_ID and row['policy_digest'] == paging.POLICY_DIGEST and
             row['max_gap_ns'] == handoff.GAP and paging.valid(base) and paging.valid(last) and
             base['boot'] == last['boot'] == boot and base['oom_kill'] == last['oom_kill'] and
             row['violations'] == [] and row['warning'] is True, 'invalid host paging witness')
        size, reads, writes = row['page_size'], row['swap_in_pages'], row['swap_out_pages']
        samples, worst, warnings = row['samples'], row['max_elapsed_ns'], row['warning_intervals']
        span = last['end_ns'] - base['end_ns']
        peak, interval = row['peak_window_bytes'], row['peak_interval_bytes']
        need(all(type(v) is int and v > 0 for v in (size, writes, samples, worst, warnings, peak, interval)) and
             type(reads) is int and reads >= 0 and last['pswpin'] - base['pswpin'] == reads and
             last['pswpout'] - base['pswpout'] == writes and warnings <= min(samples, reads+writes) and
             worst < handoff.GAP and worst <= span <= samples*worst and
             abs(span - elapsed*paging.SECOND) < handoff.GAP and interval % size == peak % size == 0 and
             interval <= peak <= (reads+writes)*size <= interval*warnings, 'unreconciled outbound paging')
        self.previous, self.last = base, last

    def sample(self, row, *, gap=None):
        before, end = self.previous, self.last
        need(handoff.paging.valid(dict(row, boot=end['boot'])) and before['end_ns'] < row['end_ns'] < end['end_ns'] and
             (gap is None or row['end_ns'] - before['end_ns'] < gap) and row['oom_kill'] == end['oom_kill'] and
             all(before[k] <= row[k] <= end[k] for k in ('pswpin', 'pswpout')), 'invalid stopped host sample')
        self.previous = row


class _Snapshot(handoff._Evidence):
    def __init__(self, source, workers):
        super().__init__(source)
        self.owners = []
        self.charges = {} if workers else None
        self.peaks = {}

    def read(self, name, mode=0o400):
        raw = super().read(name, mode)
        if name.endswith('/owner.json'):
            self.owners.append(raw)
        return raw

    def rows(self, name):
        rows = super().rows(name)
        if name.endswith('/resources.jsonl'):
            self.peaks[name] = max(r['paging']['peak_window_bytes'] for r in rows)
        if self.charges is not None and name.endswith('/worker.jsonl'):
            self.charges[name] = rows
        return rows


def read(source, *, workers=False):
    """Return counts only for a complete four-arm capture with a verified stock return."""
    grant = lease.permit(source, arena.build)
    evidence = _Snapshot(source, workers)
    plan = evidence.sealed('plan.json')
    track, boot = grant['track'], grant['boot']
    start, finish = evidence.rows(track+'.jsonl')
    need(guard.digest(plan) == PLAN and plan['run'] == str(source) and evidence.files[track+'.jsonl'] == JOURNAL,
         'wrong stopped plan or journal')
    arena.verify(plan)
    _stop(start, finish, grant, evidence.sealed(track+'.json'), PLAN)
    need(not os.path.lexists(source/'decision.json') and not os.path.lexists(source/'comparison/pollers.json') and
         {p.name for p in (source/'comparison').iterdir() if p.is_dir()} == set(arena.ORDER), 'wrong stopped bracket')
    diagnostic._pollers(evidence.sealed('comparison/pollers-return.json'), finish['at'])
    before, after = handoff._restored(evidence, boot)
    need(before == plan['predecessor'] and guard._time(evidence.sealed('comparison/router-closed.json')['at']),
         'wrong stock predecessor or listener')
    paging = evidence.sealed('comparison/paging.json')
    host = _Outbound(paging, boot, finish['elapsed'])
    handoff._stock_release(evidence, before, host)
    owners = {before['invocation'], after['invocation']}
    arms, audits, peaks = {}, {}, {}
    for label in arena.ORDER:
        saved, text, proof, peak = cta._receipts(evidence, plan, label, arena.arm_digest, host, owners, arena.rows)
        prefix = 'comparison/'+label+'/'
        need(type(peak) is int and peak == evidence.peaks[prefix+'resources.jsonl'], 'arm host peak changed')
        arms[label] = saved
        peaks[label] = peak
        audits[label] = dict(native=arena.native(text, arena.rows(saved), label), **proof)
        if workers:
            audits[label]['worker'] = evidence.charges[prefix+'worker.jsonl']
    raw = evidence.read('phase-fences.jsonl', 0o600)
    need(guard.digest(evidence.files) == EVIDENCE, 'different stopped window evidence')
    timeline = phases.account(raw, evidence.owners, arena.ORDER)
    total = timeline['global_pages']
    need(total['unknown_intervals'] == 0 and total['observed_pswpin_pages'] == paging['swap_in_pages'] and
         total['observed_pswpout_pages'] == paging['swap_out_pages'], 'phase counters do not cover the stop')
    result = arena.evaluate(arms, audits, plan, clean=False)
    need(not result['passed'] and not result['timing'], 'unsafe bracket cannot report timing')
    for audit in audits.values():
        del audit['startup_s']
    result.update(evidence={k: dict(resources=v['resources'], native=v['native']) for k, v in audits.items()},
                  phases=timeline, host_peak_by_arm=peaks, observations={k: len(arena.rows(v)) for k, v in arms.items()},
                  paging={k: paging[k] for k in ('swap_in_pages', 'swap_out_pages', 'warning_intervals',
                          'peak_interval_bytes', 'peak_window_bytes', 'page_size')},
                  outcome='unsafe', deployment=False, screen=False, plan_sha256=PLAN,
                  journal_sha256=JOURNAL, evidence_sha256=EVIDENCE)
    return result, arms, audits
