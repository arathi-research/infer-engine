"""One ticket, two fresh stock starts and a reversed revision panel. No trial image."""
from functools import partial
import os
from pathlib import Path
import sys

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_campaign_profile import Profile
import deep256_engine_ticket as lease
import deep256_isolation as isolation
import deep256_paging_fences as fences
from deep256_panel import HERE, need
import deep256_repair_power as power
import deep256_revision_build as build
import deep256_revision_evidence as audit
import deep256_revision_panel as panel
import deep256_revision_score as score


def native_inputs(run):
    # The common freeze already binds the run's build.json and all Qwen sources.
    _, _, prior = build.predecessor(run.parent)
    return {lease.ticket(run, build), *prior}


def _recipe(manifest, digest, bindings):
    control = power.manifest(HERE)
    need(manifest['engine_sha256'] == down.PINS['helpfix'] and down._exact(manifest['control'], control),
         'changed stock image or revision controls')
    return dict(order=list(panel.ORDER), profile='SOLO', primary='feedback_full', build_sha256=digest,
                control=control, bindings=bindings, bindings_sha256=guard.digest(bindings),
                arm_s=200, remaining_s=[400, 200], minimum_s=420)


def prepare(stock, run, fixtures):
    need(stock['extra_env'] == {}, 'stock revision panel forbids environment overrides')
    manifest, digest = build.manifest(run)
    return _recipe(manifest, digest, panel.manifest(fixtures))


def verify(plan):
    run = Path(plan['run'])
    grant = lease.permit(run, build)
    ticket = lease.ticket(run, build)
    manifest, digest = build.manifest(run)
    spec = _recipe(manifest, digest, plan['spec']['bindings'])
    score.validate_bindings(spec['bindings'], plan['cases'])
    # A replay checkout may have moved. Match all source pins under the single
    # original driver directory, never by collecting basenames across roots.
    inputs = plan['inputs']
    suffix = '/'+Path(__file__).name
    roots = [Path(path).parent for path in inputs if path.endswith(suffix)]
    need(len(roots) == 1, 'ambiguous revision source root')
    root = roots[0]
    grader = manifest['grader_sha256']
    need(all(inputs.get(str(root/name), {}).get('sha') == sha for name, sha in manifest['source_sha256'].items()) and
         inputs.get(str(root/'repair_checks/check.py'), {}).get('sha') == grader['check'] and
         inputs.get(str(root.parents[1]/'scripts/quality_sandbox.py'), {}).get('sha') == grader['sandbox'],
         'unbound revision sources or grader')
    cfg = plan['cfg']
    need(plan['track'] == build.TRACK and plan['issue'] == build.ISSUE and plan['campaign'] == str(run) and
         'after_paging' not in plan and plan['seconds'] == guard.limit(build.TRACK) and plan['recovery'] == guard.RESERVE and
         down._exact(plan['predecessor'], grant['predecessor']) and plan['profile'] == 'SOLO' and plan['seed'] == 173 and
         cfg['extra_env'] == {} and down._exact(plan['trial'], cfg) and down._exact(plan['spec'], spec) and
         plan['binary'] == inputs[cfg['exe']]['sha'] == manifest['engine_sha256'] and
         plan['stock_argv'] == plan['argv'] == Profile.SOLO.argv(cfg) and
         plan['minimum_s'] == spec['minimum_s'] and plan['arm_s'] == spec['arm_s'] and
         grant['build_sha256'] == digest == inputs[str(run/build.TRACK/'build.json')]['sha'] and
         inputs[str(ticket)]['sha'] == down._digest(ticket), 'unbound revision grant, launch or schedule')


def arm_digest(plan, label, cfg):
    need(label in panel.ORDER and plan['issue'] == build.ISSUE and plan['track'] == build.TRACK and
         cfg['extra_env'] == {} and down._exact(cfg, plan['cfg']) and down._exact(cfg, plan['trial']) and
         plan['binary'] == plan['inputs'][cfg['exe']]['sha'] == down.PINS['helpfix'],
         'wrong revision worker, stock image or environment')
    return plan['binary']


def execute(window, fixtures, validate):
    import deep256_host as h

    plan = window.plan
    path = window.run/'phase-fences.jsonl'
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))

    def fence(phase, unit='picker-local.service'):
        # Diagnostics only. An unavailable boundary must not mask a rejected
        # handback, and a partial file is never resumed.
        try:
            h.append(path, phase=phase, sample=fences.sample(unit))
        except OSError:
            print('Paging boundary unavailable: '+phase, file=sys.stderr)

    def compare(win):
        fence('drained')

        def measure(*args, label):
            fence(label+'-ready', win.pending_unit)
            saved = panel.measure(*args, fixtures=fixtures, bindings=plan['spec']['bindings'],
                                  label=label, cases=plan['cases'])
            fence(label+'-graded', win.pending_unit)
            return saved

        for label, required in zip(panel.ORDER, plan['spec']['remaining_s'], strict=True):
            win.budget(required)
            isolation.paused(h)
            h._router_closed()
            saved = win.arm(label, plan['cfg'], partial(measure, label=label), validate)
            fence(label+'-released')
            h._router_closed()
            isolation.paused(h)
            log = win.work/label/'engine.log'
            guard.owned(log, mode=0o600)
            audit.native(log.read_text(), panel.rows(saved))

    with isolation.suspend(h, window.run, window.work, track=build.TRACK):
        fence('stock')
        try:
            window.execute(compare)
        finally:
            fence('returned')
    # Only the completed, restored ledger can enter the same audit as replay.
    _, decision = lease.decision(window.run, down._digest(window.ledger.path), sys.modules[__name__])
    return decision['result']


if __name__ == '__main__':
    lease.main(sys.modules[__name__])
