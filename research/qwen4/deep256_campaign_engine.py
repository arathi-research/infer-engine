"""One stock / CTA256 / CTA256 / stock coding bracket. No installation or retry."""
import argparse
import fcntl
from functools import partial
import json
import os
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
import deep256_isolation as isolation
from deep256_panel import need


def ticket(run):
    return run.parent/f'public-{ISSUE}-{TRACK}.ticket'


def permit(run):
    guard.private(run, run.parent, ISSUE)
    path = ticket(run)
    guard.owned(path, mode=0o400)
    grant = down._json(path.read_bytes())
    owner, _, _ = build.predecessor(run.parent)
    need(grant['run'] == str(run) and grant['track'] == TRACK and grant['issue'] == ISSUE and
         grant['seconds'] == guard.ENGINE_CAP and guard._time(grant['at']) and
         grant['predecessor'] == owner and grant['boot'] == owner['boot'], 'wrong engine ticket or predecessor')
    return grant


class Ticket(guard.Ledger):
    total = guard.ENGINE_CAP
    caps = {TRACK: total}

    def __init__(self, run, boot, grant):
        path = run/(TRACK+'.jsonl')
        need(grant['boot'] == boot and grant['issue'] == ISSUE and grant['track'] == TRACK and
             grant['run'] == str(run) and not any(os.path.lexists(p) for p in
             (path, path.with_suffix('.json'), run/'comparison', run/'decision.json')), 'spent or foreign engine ticket')
        super().__init__(path, boot, [guard.initial(boot, grant['at'])])
        self.prev = guard.digest(grant)

    def reserve(self, issue, track, plan):
        need(issue == ISSUE and track == TRACK, 'wrong engine ticket scope')
        return super().reserve(issue, track, plan)


def trial(stock, run):
    return dict(stock, exe=str(run/TRACK/'strata'))


def native_inputs(run):
    m, _, _ = build.manifest(run)
    _, _, prior = build.predecessor(run.parent)
    return {ticket(run), build.PIN, *prior, *map(Path, m['inputs'])}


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
    grant = permit(run)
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
         inputs[str(ticket(run))]['sha'] == down._digest(ticket(run)) and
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


def _review(run, journal):
    grant = permit(run)
    evidence = isolation.handoff._Evidence(run)
    plan = evidence.sealed('plan.json')
    verify(plan)
    start, finish = evidence.rows(TRACK+'.jsonl')
    elapsed = finish['at']-start['at']
    boot = grant['boot']
    need(plan['run'] == str(run) and evidence.files[TRACK+'.jsonl'] == journal and start == evidence.sealed(TRACK+'.json')
         and down._exact(start, dict(event='reserve', issue=ISSUE, track=TRACK, boot=boot, at=start['at'],
              prev=guard.digest(grant), seconds=guard.ENGINE_CAP, plan=guard.digest(plan))) and
         grant['at'] <= start['at'] <= grant['at']+guard.LIFETIME-guard.ENGINE_CAP and
         down._exact(finish, dict(event='finish', issue=ISSUE, track=TRACK, boot=boot, prev=guard.digest(start),
              at=finish['at'], elapsed=elapsed, outcome='completed', restored=True)) and 0 < elapsed <= guard.ENGINE_CAP,
         'incomplete or different engine reservation')
    result = audit.review(evidence, plan, start, finish, arm_digest)
    return evidence, dict(plan=start['plan'], deployment=False, result=result, charged_s=elapsed,
                          remaining_s=guard.ENGINE_CAP-elapsed)


def replay(run, journal):
    evidence, expected = _review(run, journal)
    decision = evidence.sealed('decision.json')
    need(down._exact(decision, expected), 'engine decision changed on replay')
    return dict(decision, evidence_sha256=guard.digest(evidence.files), journal_sha256=journal)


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
    _, decision = _review(window.run, down._digest(window.ledger.path))
    return decision['result']


def run_once(args):
    import deep256_host as h
    import run_deep256_campaign as driver

    run = args.run
    driver.gpu_data_root.require_shared_data_root()
    guard.private(run, h.D, ISSUE)
    boot = h.rt.boot_id()
    path = run/'plan.json'
    lock = os.open(run, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'freeze':
            need(not os.path.lexists(path) and not os.path.lexists(ticket(run)), 'engine ticket already issued')
            prior, _, _ = build.predecessor(h.D, full=True)
            row, owner = h.active(h.rt)
            h.attest(row, h.control(), down.PINS['helpfix'], profile=Profile.SOLO)
            need(prior == owner and guard.digest(owner) == args.owner_sha256 and boot == owner['boot'] and
                 build.manifest(run)[1] == args.build_sha256, 'unexpected owner or build')
            h.save(ticket(run), dict(at=guard.clock(), boot=boot, issue=ISSUE, track=TRACK, seconds=guard.ENGINE_CAP,
                                      run=str(run), predecessor=owner, build_sha256=args.build_sha256))
        ledger = Ticket(run, boot, permit(run))
        plan, fixtures = driver.freeze(run, ISSUE, TRACK, run, sys.modules[__name__])
        if args.action == 'freeze':
            h.save(path, plan)
            print(guard.digest(plan))
            return
        guard.owned(path, mode=0o400)
        need(guard.digest(down._json(path.read_bytes())) == guard.digest(plan) == args.plan_sha256,
             'engine plan or input drift')
        driver.launch(run, plan, fixtures, ledger, sys.modules[__name__])
        print(json.dumps(replay(run, down._digest(ledger.path)), sort_keys=True, allow_nan=False))
    finally:
        os.close(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('build', 'freeze', 'execute', 'replay'):
        sub = actions.add_parser(name)
        sub.add_argument('run', type=Path)
        if name == 'freeze':
            sub.add_argument('--build-sha256', required=True)
            sub.add_argument('--owner-sha256', required=True)
        elif name == 'execute':
            sub.add_argument('--plan-sha256', required=True)
        elif name == 'replay':
            sub.add_argument('--journal-sha256', required=True)
            sub.add_argument('--evidence-sha256', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'build':
        print(json.dumps(build.build(args.run), sort_keys=True))
    elif args.action == 'replay':
        result = replay(args.run, args.journal_sha256)
        need(result['evidence_sha256'] == args.evidence_sha256, 'changed engine evidence')
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    else:
        run_once(args)


if __name__ == '__main__':
    main()
