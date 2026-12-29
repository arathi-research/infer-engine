"""Run one fixed bracket and replay only an authenticated, fully restored ledger."""
from functools import partial
import os
import sys

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_cta_evidence as cta
import deep256_dual_build as admission
import deep256_engine_ticket as lease
import deep256_isolation as isolation
from deep256_isolation import handoff
import deep256_paging_fences as fences
from deep256_panel import Invalid, need
import deep256_revision_diagnostic as diagnostic


def execute(window, fixtures, validate, study):
    import deep256_host as h

    plan = window.plan
    path = window.run/'phase-fences.jsonl'
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    reclaim = study.build.TRACK in guard.RECLAIM_TRACKS
    if reclaim:
        import deep256_reclaim_baseline as baseline
        counters = window.run/'reclaim.jsonl'
        os.close(os.open(counters, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))

    def fence(phase, unit='picker-local.service'):
        try:
            h.append(path, phase=phase, sample=fences.sample(unit))
        except OSError:
            # Never displace the controller's recovery path for an optional observation.
            print('Paging boundary unavailable: '+phase, file=sys.stderr)
        if reclaim:
            try:
                h.append(counters, phase=phase, sample=baseline.sample())
            except (OSError, Invalid):
                # A missing edge invalidates replay, not the duty to restore stock.
                print('Kernel boundary unavailable: '+phase, file=sys.stderr)

    def compare(win):
        fence('drained')

        def measure(*args, label):
            fence(label+'-ready', win.pending_unit)
            saved = study.measure(*args, fixtures=fixtures, label=label, plan=plan)
            fence(label+'-graded', win.pending_unit)
            return saved

        for label, required in zip(study.ORDER, plan['spec']['remaining_s'], strict=True):
            win.budget(required)
            isolation.paused(h)
            h._router_closed()
            cfg = study.configuration(plan, label)
            saved = win.arm(label, cfg, partial(measure, label=label), validate)
            fence(label+'-released')
            h._router_closed()
            isolation.paused(h)
            study.validate(saved, plan, label)
            log = win.work/label/'engine.log'
            guard.owned(log, mode=0o600)
            study.native(log.read_text(), study.rows(saved), label)

    with isolation.suspend(h, window.run, window.work, track=study.build.TRACK):
        fence('stock')
        try:
            window.execute(compare)
        finally:
            fence('returned')
    _, decision = lease.decision(window.run, down._digest(window.ledger.path), study)
    return decision['result']


class Audit:
    def __init__(self, study):
        self.study = study

    def review(self, evidence, plan, start, finish, digest):
        # Called by the engine-ticket verifier only on a completed reservation.
        need(finish['outcome'] == 'completed' and digest is self.study.arm_digest, 'not a completed ticket')
        return self.collect(evidence, plan, start, finish)[0]

    def collect(self, evidence, plan, start, finish):
        study = self.study
        boot = start['boot']
        clean = finish['outcome'] == 'completed'
        before, after = handoff._restored(evidence, boot)
        need(before == plan['predecessor'] and guard._time(evidence.sealed('comparison/router-closed.json')['at']),
             'stock or listener handoff drift')
        if clean:
            isolation.verify_pollers(evidence, 'comparison/', start['at'], finish['at'], track=study.build.TRACK)
        else:
            need(finish['outcome'] == 'rejected' and not os.path.lexists(evidence.run/'decision.json') and
                 not os.path.lexists(evidence.run/'comparison/pollers.json'), 'invalid diagnostic return')
            diagnostic._pollers(evidence.sealed('comparison/pollers-return.json'), finish['at'])
        paging = evidence.sealed('comparison/paging.json')
        host = handoff._Host(paging, boot, finish['elapsed'], clean=clean)
        handoff._stock_release(evidence, before, host)
        if not clean:
            host = diagnostic._DiagnosticSamples(host)
        owners = {before['invocation'], after['invocation']}
        need({p.name for p in (evidence.run/'comparison').iterdir() if p.is_dir()} == set(study.ORDER),
             'incomplete or unexpected bracket')
        arms, audits = {}, {}
        for label in study.ORDER:
            saved, text, proof = cta.released(evidence, plan, label, study.arm_digest, host, owners, study.rows)
            arms[label] = saved
            audits[label] = dict(native=study.native(text, study.rows(saved), label), **proof)
        if os.path.lexists(evidence.run/'phase-fences.jsonl'):
            evidence.read('phase-fences.jsonl', 0o600)
        result = study.evaluate(arms, audits, plan, clean=clean)
        if study.build.TRACK in guard.RECLAIM_TRACKS:
            import deep256_reclaim_edges as edges
            need('phase-fences.jsonl' in evidence.files, 'missing paging fences')
            result['kernel'] = edges.check(evidence.rows('reclaim.jsonl'), study.ORDER, boot, paging)
        public = {label: dict(native=a['native'], resources=a['resources']) for label, a in audits.items()}
        result.update(evidence=public, paging={k: paging[k] for k in ('swap_in_pages', 'swap_out_pages',
                      'warning_intervals', 'peak_window_bytes', 'peak_interval_bytes')})
        return result, arms, audits


class _Workers(handoff._Evidence):
    """Retain the exact charge stream consumed by cta.released, without reopening it."""
    def __init__(self, run):
        super().__init__(run)
        self.samples = {}

    def rows(self, name):
        values = super().rows(name)
        if name.endswith('/worker.jsonl'):
            self.samples[name] = values
        return values


def read(run, study, *, journal_sha256, plan_sha256, workers=False):
    """Reopen the original receipts. A bounded inbound warning can never authorize timing."""
    grant = lease.permit(run, study.build)
    evidence = _Workers(run) if workers else handoff._Evidence(run)
    plan = evidence.sealed('plan.json')
    study.verify(plan)
    need(plan['run'] == str(run) and guard.digest(plan) == plan_sha256, 'plan identity drift')
    clean = evidence.sealed('comparison/paging.json')['warning'] is False
    start, finish = admission.reservation(evidence, plan, grant, outcome='completed' if clean else 'rejected')
    need(evidence.files[study.build.TRACK+'.jsonl'] == journal_sha256, 'wrong bracket journal')
    result, arms, audits = study.audit.collect(evidence, plan, start, finish)
    if clean:
        saved = evidence.sealed('decision.json')
        need(down._exact(saved, dict(plan=plan_sha256, result=result, deployment=False,
                                     charged_s=finish['elapsed'], remaining_s=start['seconds']-finish['elapsed'])),
             'changed campaign decision')
    else:
        need(not result['timing'] and not result['passed'], 'unexpected diagnostic timing')
    if workers:
        for label, item in audits.items():
            item['worker'] = evidence.samples['comparison/'+label+'/worker.jsonl']
    return result, arms, audits, plan, guard.digest(evidence.files)
