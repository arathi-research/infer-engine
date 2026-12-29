"""One-shot private engine studies. Never inherit or extend an earlier budget."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_campaign_profile import Profile
import deep256_isolation as isolation
from deep256_panel import need


def ticket(run, source):
    need((source.ISSUE, source.TRACK) in ((89, guard.ENGINE), (91, guard.VERIFIER),
                                         (93, guard.PREFILL), (95, guard.STEP), (113, guard.REVISION),
                                         (137, guard.HARD), (138, guard.ARENA), (167, guard.PROJECT),
                                         (168, guard.MATCHED)),
         'unknown engine study')
    return run.parent/f'public-{source.ISSUE}-{source.TRACK}.ticket'


def permit(run, source):
    guard.private(run, run.parent, source.ISSUE)
    path = ticket(run, source)
    guard.owned(path, mode=0o400)
    grant = down._json(path.read_bytes())
    owner, _, _ = source.predecessor(run.parent)
    need(grant['run'] == str(run) and grant['track'] == source.TRACK and grant['issue'] == source.ISSUE and
         grant['seconds'] == guard.limit(source.TRACK) and guard._time(grant['at']) and
         grant['predecessor'] == owner and grant['boot'] == owner['boot'], 'wrong engine ticket or predecessor')
    return grant


class Ticket(guard.Ledger):
    def __init__(self, run, boot, grant, source):
        ticket(run, source)
        self.issue, self.track = source.ISSUE, source.TRACK
        self.total = guard.limit(self.track)
        self.caps = {self.track: self.total}
        path = run/(self.track+'.jsonl')
        need(grant['boot'] == boot and grant['issue'] == self.issue and grant['track'] == self.track and
             grant['run'] == str(run) and not any(os.path.lexists(p) for p in
             (path, path.with_suffix('.json'), run/'comparison', run/'decision.json')), 'spent or foreign engine ticket')
        super().__init__(path, boot, [guard.initial(boot, grant['at'])])
        self.prev = guard.digest(grant)

    def reserve(self, issue, track, plan):
        need(issue == self.issue and track == self.track, 'wrong engine ticket scope')
        return super().reserve(issue, track, plan)


def decision(run, journal, study):
    source = study.build
    grant = permit(run, source)
    issue, track = source.ISSUE, source.TRACK
    cap = guard.limit(track)
    evidence = isolation.handoff._Evidence(run)
    plan = evidence.sealed('plan.json')
    study.verify(plan)
    start, finish = evidence.rows(track+'.jsonl')
    elapsed = finish['at']-start['at']
    boot = grant['boot']
    need(plan['run'] == str(run) and evidence.files[track+'.jsonl'] == journal and start == evidence.sealed(track+'.json')
         and down._exact(start, dict(event='reserve', issue=issue, track=track, boot=boot, at=start['at'],
              prev=guard.digest(grant), seconds=cap, plan=guard.digest(plan))) and
         grant['at'] <= start['at'] <= grant['at']+guard.LIFETIME-cap and
         down._exact(finish, dict(event='finish', issue=issue, track=track, boot=boot, prev=guard.digest(start),
              at=finish['at'], elapsed=elapsed, outcome='completed', restored=True)) and 0 < elapsed <= cap,
         'incomplete or different engine reservation')
    result = study.audit.review(evidence, plan, start, finish, study.arm_digest)
    return evidence, dict(plan=start['plan'], deployment=False, result=result, charged_s=elapsed, remaining_s=cap-elapsed)


def replay(run, journal, study):
    evidence, expected = decision(run, journal, study)
    saved = evidence.sealed('decision.json')
    need(down._exact(saved, expected), 'engine decision changed on replay')
    return dict(saved, evidence_sha256=guard.digest(evidence.files), journal_sha256=journal)


def run_once(args, study):
    import deep256_host as h
    import run_deep256_campaign as driver

    run, source = args.run, study.build
    driver.gpu_data_root.require_shared_data_root()
    guard.private(run, h.D, source.ISSUE)
    boot = h.rt.boot_id()
    path, grant = run/'plan.json', ticket(run, source)
    lock = os.open(run, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'freeze':
            need(not os.path.lexists(path) and not os.path.lexists(grant), 'engine ticket already issued')
            prior, _, _ = source.predecessor(h.D, full=True)
            row, owner = h.active(h.rt)
            h.attest(row, h.control(), down.PINS['helpfix'], profile=Profile.SOLO)
            need(prior == owner and guard.digest(owner) == args.owner_sha256 and boot == owner['boot'] and
                 source.manifest(run)[1] == args.build_sha256, 'unexpected owner or build')
            h.save(grant, dict(at=guard.clock(), boot=boot, issue=source.ISSUE, track=source.TRACK,
                               seconds=guard.limit(source.TRACK), run=str(run), predecessor=owner,
                               build_sha256=args.build_sha256))
        ledger = Ticket(run, boot, permit(run, source), source)
        plan, fixtures = driver.freeze(run, source.ISSUE, source.TRACK, run, study)
        if args.action == 'freeze':
            h.save(path, plan)
            print(guard.digest(plan))
            return
        guard.owned(path, mode=0o400)
        need(guard.digest(down._json(path.read_bytes())) == guard.digest(plan) == args.plan_sha256,
             'engine plan or input drift')
        driver.launch(run, plan, fixtures, ledger, study)
        print(json.dumps(replay(run, down._digest(ledger.path), study), sort_keys=True, allow_nan=False))
    finally:
        os.close(lock)


def main(study, *alternatives):
    parser = argparse.ArgumentParser(description=study.__doc__)
    if alternatives:
        studies = {s.build.TRACK: s for s in (study, *alternatives)}
        parser.add_argument('--track', choices=studies, default=study.build.TRACK)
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
    if alternatives:
        study = studies[args.track]
    os.umask(0o077)
    if args.action == 'build':
        print(json.dumps(study.build.build(args.run), sort_keys=True))
    elif args.action == 'replay':
        result = replay(args.run, args.journal_sha256, study)
        need(result['evidence_sha256'] == args.evidence_sha256, 'changed engine evidence')
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    else:
        run_once(args, study)
