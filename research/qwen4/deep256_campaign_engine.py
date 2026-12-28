"""One stock / CTA256 / CTA256 / stock coding bracket. No installation or retry."""
from functools import partial
from pathlib import Path
import sys

import deep256_campaign as campaign
import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_campaign_profile import Profile
import deep256_cta_build as build
from deep256_cta_build import ISSUE, TRACK
import deep256_cta_evidence as audit
import deep256_cta_panel as panel
import deep256_engine_ticket as lease
import deep256_isolation as isolation
from deep256_panel import need


def trial(stock, run):
    return dict(stock, exe=str(run/TRACK/'strata'))


def native_inputs(run):
    m, _, _ = build.manifest(run)
    _, _, prior = build.predecessor(run.parent)
    return {lease.ticket(run, build), build.PIN, *prior, *map(Path, m['inputs'])}


def _recipe(stock, run, long_manifest, digest, pin):
    # Admission estimates, not deadlines. Allow 120 s per worker plus the
    # final transfer grader. Each writer enforces its own full (up to two
    # checks) reserve; the host's 180 s for recovery is never available.
    per_worker = 120
    grading = campaign.checks(campaign.tasks()[-1])*campaign.CHECK_SECONDS
    remaining = [n*per_worker+grading for n in range(len(panel.ORDER), 0, -1)]
    return dict(order=list(panel.ORDER), profile='SOLO', trial=trial(stock, run), trial_binary=pin,
                build_sha256=digest, prior_evidence=build.EVIDENCE, long_manifest=long_manifest,
                minimum_s=20+remaining[0], arm_s=per_worker, remaining_s=remaining,
                primary='verified/h', retries=0, check_s=campaign.CHECK_SECONDS)


def prepare(stock, run, fixtures):
    m, digest, pin = build.manifest(run)
    down.verify_build(m)
    return _recipe(stock, run, panel.long_manifest(fixtures), digest, pin)


def verify(plan):
    run = Path(plan['run'])
    grant = lease.permit(run, build)
    m, digest, pin = build.manifest(run)
    spec = _recipe(plan['cfg'], run, plan['spec']['long_manifest'], digest, pin)
    inputs = plan['inputs']
    need(plan['track'] == TRACK and plan['issue'] == ISSUE and plan['campaign'] == str(run) and
         'after_paging' not in plan and plan['seconds'] == guard.ENGINE_CAP and plan['recovery'] == guard.RESERVE and
         plan['predecessor'] == grant['predecessor'] and plan['profile'] == 'SOLO' and plan['seed'] == 173 and
         plan['binary'] == down.PINS['helpfix'] == inputs[plan['cfg']['exe']]['sha'] and
         not plan['cfg']['extra_env'] and plan['trial'] == spec['trial'] and down._exact(plan['spec'], spec) and
         plan['stock_argv'] == Profile.SOLO.argv(plan['cfg']) and plan['argv'] == Profile.SOLO.argv(plan['trial']) and
         plan['minimum_s'] == spec['minimum_s'] and plan['arm_s'] == spec['arm_s'] and
         grant['build_sha256'] == digest == inputs[str(run/TRACK/'build.json')]['sha'] and
         inputs[str(lease.ticket(run, build))]['sha'] == down._digest(lease.ticket(run, build)) and
         all(inputs[k]['sha'] == v['sha256'] for group in ('inputs', 'outputs') for k, v in m[group].items()),
         'unbound engine, trial settings or launch order')


def arm_digest(plan, label, cfg):
    candidate = label in ('B1', 'B2')
    expected = trial(plan['cfg'], Path(plan['run'])) if candidate else plan['cfg']
    sha = build.PIN.read_text().strip() if candidate else down.PINS['helpfix']
    need(label in panel.ORDER and plan['issue'] == ISSUE and plan['track'] == TRACK and not cfg['extra_env'] and
         cfg == expected and plan['inputs'][cfg['exe']]['sha'] == sha and
         (plan['spec']['trial_binary'] if candidate else plan['binary']) == sha, 'wrong engine arm or environment')
    return sha


def execute(window, fixtures, validate):
    import deep256_host as h

    plan = window.plan
    measure = partial(panel.measure, fixtures=fixtures, manifest=plan['cases'], long_manifest=plan['spec']['long_manifest'])

    def compare(win):
        for label, required in zip(panel.ORDER, plan['spec']['remaining_s'], strict=True):
            win.budget(required)
            isolation.paused(h)
            h._router_closed()
            cfg = plan['trial'] if label.startswith('B') else plan['cfg']
            print('Starting private worker '+label, file=sys.stderr, flush=True)
            saved = win.arm(label, cfg, measure, validate)
            h._router_closed()
            isolation.paused(h)
            log = win.work/label/'engine.log'
            guard.owned(log, mode=0o600)
            audit.native(log.read_text(), panel.rows(saved), label.startswith('B'))
            print('Released and audited '+label, file=sys.stderr, flush=True)

    with isolation.suspend(h, window.run, window.work, track=TRACK):
        window.execute(compare)
    # Grade the bracket only after the router, active generation, observers
    # and final paging sample have returned. Reuse exactly the replay path.
    _, decision = lease.decision(window.run, down._digest(window.ledger.path), sys.modules[__name__])
    return decision['result']


if __name__ == '__main__':
    lease.main(sys.modules[__name__])
