"""A single-use packed projection window. Older tickets are read-only."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import sys

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_isolation as isolation
import deep256_matrix_shapes as shapes
from deep256_panel import need
import deep256_scale_events as events
import deep256_scale_provenance as provenance
from deep256_scale_events import ORDER
import deep256_stream_score as scoring
import deep256_stream_study as stream
from deep256_stream_study import ISSUE, TRACK

JOURNALS = {'expert-arithmetic.jsonl': 'd0c28bfe7f0efab69f743196fe50d0f97ca3035b4ac988788376a806df1ab827',
            'dense-mma.jsonl': 'b68414a0c5f470b6a93630c57a7262a42a89e94664975965bafc155c455c7a6e'}
BANNER = b'strata q8 inplace: eligible dense Q8_0 matrices packed in-place (+0 MiB VRAM)\n'


def _study(issue):
    need(issue in (80, events.ISSUE, ISSUE), 'unregistered projection')
    return stream if issue == ISSUE else events


def ticket(run, *, issue=ISSUE):
    # One per issue, not one per randomly named build directory.
    return run.parent/f'public-{issue}-{_study(issue).TRACK}.ticket'


def historical(directory, root, boot):
    guard.private(directory, root)
    for name, digest in JOURNALS.items():
        path = directory/name
        guard.owned(path, mode=0o600)
        need(down._digest(path) == digest, 'changed terminal campaign')
    _, last = map(down._json, (directory/'dense-mma.jsonl').read_bytes().splitlines())
    need(last['event'] == 'finish' and last['outcome'] == 'unsafe' and last['boot'] != boot,
         'requires a separate boot after the terminal campaign')


def permit(run):
    # Only the reader can follow a historic ticket. Creation, execution and
    # reservation all require the current issue independently.
    issue = next((i for i in (80, events.ISSUE) if run.name.startswith(f'public-{i}-')), ISSUE)
    guard.private(run, run.parent, issue)
    path = ticket(run, issue=issue)
    guard.owned(path, mode=0o400)
    receipt = down._json(path.read_bytes())
    need(receipt['run'] == str(run) and receipt['track'] == _study(issue).TRACK and receipt['issue'] == issue and
         receipt['seconds'] == guard.SCALE_CAP and receipt['boot'] == receipt['predecessor']['boot'] and
         guard._time(receipt['at']), 'wrong scale ticket')
    historical(Path(receipt['history']), run.parent, receipt['boot'])
    return receipt


class Ticket(guard.Ledger):
    caps = {TRACK: guard.SCALE_CAP}
    total = guard.SCALE_CAP

    def __init__(self, run, boot, grant):
        need(grant['issue'] == ISSUE and grant['boot'] == boot and grant['run'] == str(run),
             'ticket issue, boot or directory changed')
        path = run/(TRACK+'.jsonl')
        need(not any(os.path.lexists(p) for p in (path, path.with_suffix('.json'), run/'comparison',
                                                 run/'decision.json')), 'ticket spent or interrupted')
        super().__init__(path, boot, [guard.initial(boot, grant['at'])])
        self.prev = guard.digest(grant)

    def reserve(self, issue, track, plan):
        need(issue == ISSUE and track == TRACK, 'wrong ticket scope')
        return super().reserve(issue, track, plan)


def native_inputs(run):
    m, ref = stream.manifests(run)
    prior = Path(permit(run)['history'])
    _, paths = provenance.completed(run.parent)
    return {ticket(run), stream.PIN, *paths, *(prior/name for name in JOURNALS), *map(Path, m['inputs']),
            *map(Path, ref['inputs']), *map(Path, ref['outputs'])}


def prepare(run, track, fixtures):
    from deep256_campaign_device import UNIT_S
    need(track == TRACK, 'unexpected projection track')
    m, ref = stream.manifests(run)
    down.verify_build(m)
    down.verify_build(ref)
    return stream.recipe(run, m, ref, UNIT_S)


def verify(plan):
    from deep256_campaign_device import UNIT_S
    run = Path(plan['run'])
    grant = permit(run)
    study = _study(grant['issue'])
    m, ref = study.manifests(run)
    inputs = plan['inputs']
    # Audit may run from a later checkout. Bind the original pin beside the
    # measured module to the exact executable approved by this reader.
    module_name = Path(study.__file__).name
    module, = (p for p in map(Path, m['inputs']) if p.name == module_name)
    spec = study.recipe(run, m, ref, UNIT_S)
    if grant['issue'] != 80:
        previous = provenance.completed if study is stream else provenance.prior
        owner, paths = previous(run.parent)
        need(grant['predecessor'] == owner and all(inputs[str(p)]['sha'] == down._digest(p) for p in paths),
             'different projection predecessor or evidence')
    permit_path = ticket(run, issue=grant['issue'])
    need(plan['track'] == study.TRACK and plan['issue'] == grant['issue'] and plan['campaign'] == str(run) and
         'after_paging' not in plan and plan['seconds'] == guard.SCALE_CAP and plan['recovery'] == guard.RESERVE and
         plan['predecessor'] == grant['predecessor'] and plan['cfg'] == plan['trial'] and plan['profile'] == 'SOLO' and
         plan['binary'] == down.PINS['helpfix'] == inputs[plan['cfg']['exe']]['sha'] and
         down._exact(plan['spec'], spec) and plan['minimum_s'] == spec['minimum_s'] and plan['arm_s'] == spec['arm_s'] and
         grant['build_sha256'] == spec['build_sha256'] == inputs[str(run/study.TRACK/'build.json')]['sha'] and
         inputs[str(permit_path)]['sha'] == down._digest(permit_path) and
         inputs[str(module.with_name(study.PIN.name))]['sha'] == down._digest(study.PIN) and
         all(inputs[str(Path(grant['history'])/name)]['sha'] == sha for name, sha in JOURNALS.items()) and
         all(inputs[k]['sha'] == v['sha256'] for obj in (m, ref) for group in ('inputs', 'outputs')
             for k, v in obj[group].items()) and
         down._digest(Path(spec['probes']['parity']['probe_argv'][0])) == spec['parity_sha256'],
         'projection ticket, build or launch drift')
    return dict(host=ref['result']['host'], linked=m['linked']) if study is stream else ref['result']


def compare(window, validate, probe, reference):
    window.budget(len(ORDER)*window.plan['arm_s'])
    frames = []
    for name in ORDER:
        raw = probe(window, name, validate)
        shapes.write(window.work/(name+'.jsonl'), raw)
        if name == 'parity':
            scoring.device_proof(raw, reference)
        need((window.work/name/'device.log').read_bytes() == BANNER, 'unexpected scale probe diagnostics')
        frames.append(raw)
    return frames


def _coverage(evidence, start, finish):
    isolation.verify_pollers(evidence, 'comparison/', start['at'], finish['at'])
    # The router receipt is wall time, unlike the boot-clock ledger.
    closed = evidence.sealed('comparison/router-closed.json')
    need(guard._time(closed['at']), 'missing public listener shutdown')


def execute(window, fixtures, validate):
    import deep256_host as h
    import deep256_campaign_handoff as handoff
    from deep256_campaign_device import _probe

    def isolated_probe(w, name, check):
        isolation.paused(h)
        h._router_closed()
        frame = _probe(w, name, check)
        h._router_closed()
        isolation.paused(h)
        return frame

    need(window.plan['issue'] == ISSUE, 'historic scale comparison is read-only')
    reference = verify(window.plan)
    with isolation.suspend(h, window.run, window.work):
        parity, timing = window.execute(lambda w: compare(w, validate, isolated_probe, reference))
    evidence = handoff._Evidence(window.run)
    _coverage(evidence, *evidence.rows(TRACK+'.jsonl'))
    # Never spend the recovery reserve on bootstrap resampling or report a
    # timing before both releases and the independent final paging sample.
    return scoring.score(parity, timing, reference)


def _blocked_return(evidence, handoff, boot):
    need(not any(os.path.lexists(evidence.run/path) for path in
                 ('comparison/restored.json', 'comparison/verified.json', 'decision.json')),
         'unexpected final receipt on a stopped return')
    log, = evidence.rows('ledger.jsonl')
    router = handoff._owner(evidence.sealed('comparison/router-before.json'))
    closed = evidence.sealed('comparison/router-closed.json')
    resumed = handoff._owner(evidence.sealed('comparison/router-after.json'))
    need(log['event'] == 'return-blocked' and log['reason'] == 'foreign client: ESTAB on port 8090' and
         guard._time(closed['at']) and guard._time(log['at']) and closed['at'] <= log['at'] and
         router['unit'] == resumed['unit'] and router['group'] == resumed['group'] and
         router['invocation'] != resumed['invocation'], 'unbound router stop')
    return handoff._owner(evidence.sealed('comparison/before.json'), boot)


def _receipt(run, journal, *, stopped):
    import deep256_host  # establish the sealed paging reader path
    import deep256_campaign_handoff as handoff

    grant = permit(run)
    boot, issue = grant['boot'], grant['issue']
    evidence = handoff._Evidence(run)
    plan = evidence.sealed('plan.json')
    track = grant['track']
    start, finish = evidence.rows(track+'.jsonl')
    elapsed = finish['at']-start['at']
    need(stopped == (issue == 80) and plan['run'] == str(run) and evidence.files[track+'.jsonl'] == journal and
         start == evidence.sealed(track+'.json') and start == dict(event='reserve', issue=issue, track=track,
            boot=boot, at=start['at'], prev=guard.digest(grant), seconds=guard.SCALE_CAP, plan=guard.digest(plan)) and
         grant['at'] <= start['at'] <= grant['at']+guard.LIFETIME-guard.SCALE_CAP and
         down._exact(finish, dict(event='finish', issue=issue, track=track, boot=boot, prev=guard.digest(start),
                        at=finish['at'], elapsed=elapsed, outcome='unsafe' if stopped else 'completed',
                        restored=not stopped)) and 0 < elapsed <= guard.SCALE_CAP, 'invalid or incomplete GPU journal')
    reference = verify(plan)
    if stopped:
        before = _blocked_return(evidence, handoff, boot)
        owners = {before['invocation']}
    else:
        before, after = handoff._restored(evidence, boot)
        _coverage(evidence, start, finish)
        owners = {before['invocation'], after['invocation']}
    need(before == grant['predecessor'], 'unbound GPU handback')
    host = handoff._Host(evidence.sealed('comparison/paging.json'), boot, elapsed, clean=True)
    handoff._stock_release(evidence, before, host)
    frames = []
    for name in ORDER:
        owner = handoff._probe(evidence, plan['spec'], name, boot, host, expected_log=BANNER)
        raw = evidence.read('comparison/'+name+'.jsonl')
        exit_state = evidence.sealed('comparison/'+name+'/exit.json')
        receipt = evidence.sealed('comparison/'+name+'/receipt.json')
        need(owner['invocation'] not in owners and receipt['bytes'] == len(raw) and
             down._exact(exit_state, dict(rc=0, clean=True, parity_rejected=False)), 'invalid scale release')
        owners.add(owner['invocation'])
        frames.append(raw)
    if stopped:
        return dict(events.diagnostics(*frames, reference), outcome='blocked', handback_verified=False,
                    evidence_sha256=guard.digest(evidence.files), journal_sha256=journal, plan_sha256=start['plan'])
    result = (scoring if issue == ISSUE else events).score(*frames, reference)
    decision = evidence.sealed('decision.json')
    need(down._exact(decision, dict(plan=start['plan'], deployment=False, result=result,
         charged_s=elapsed, remaining_s=guard.SCALE_CAP-elapsed)), 'different scale result')
    return dict(decision, evidence_sha256=guard.digest(evidence.files), journal_sha256=journal)


def replay(run, journal):
    return _receipt(run, journal, stopped=False)


def audit_stop(run, journal):
    """Read-only diagnostic: no scoring, authorization or handback repair."""
    return _receipt(run, journal, stopped=True)


def run_once(args):
    import deep256_host as h
    import run_deep256_campaign as driver

    run = args.run
    driver.gpu_data_root.require_shared_data_root()
    guard.private(run, h.D, ISSUE)
    boot = h.rt.boot_id()
    path = run/'plan.json'
    with ExitStack() as stack:
        lock = os.open(run, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
        stack.callback(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'freeze':
            prior = Path(os.environ['DEEP256_CAMPAIGN_DIR'])
            historical(prior, h.D, boot)
            need(down._digest(run/TRACK/'build.json') == args.build_sha256 and not os.path.lexists(path),
                 'unknown or already frozen build')
            row, owner = h.active(h.rt)
            h.attest(row, h.control(), down.PINS['helpfix'], profile=driver.Profile.SOLO)
            previous, _ = provenance.completed(h.D, full=True)
            need(owner == previous and guard.digest(owner) == args.owner_sha256 and boot == owner['boot'],
                 'different stock generation')
            data = dict(at=guard.clock(), boot=boot, issue=ISSUE, track=TRACK, seconds=guard.SCALE_CAP,
                        run=str(run), history=str(prior), predecessor=owner, build_sha256=args.build_sha256)
            shapes.write(ticket(run), (json.dumps(data, sort_keys=True)+'\n').encode())
        grant = permit(run)
        ledger = Ticket(run, boot, grant)
        plan, fixtures = driver.freeze(run, ISSUE, TRACK, run, sys.modules[__name__])
        if args.action == 'freeze':
            h.save(path, plan)
            print(guard.digest(plan))
            return
        guard.owned(path, mode=0o400)
        need(guard.digest(down._json(path.read_bytes())) == guard.digest(plan) == args.plan_sha256,
             'scale plan or input drift')
        driver.launch(run, plan, fixtures, ledger, sys.modules[__name__])
        journal = down._digest(ledger.path)
        print(json.dumps(replay(run, journal), sort_keys=True, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('build', 'freeze', 'execute', 'replay', 'audit-stop'):
        sub = actions.add_parser(name)
        sub.add_argument('run', type=Path)
        if name == 'build':
            sub.add_argument('reference', type=Path)
            sub.add_argument('inventory', type=Path)
        if name == 'freeze':
            sub.add_argument('--build-sha256', required=True)
            sub.add_argument('--owner-sha256', required=True)
        if name == 'execute':
            sub.add_argument('--plan-sha256', required=True)
        if name in ('replay', 'audit-stop'):
            sub.add_argument('--journal-sha256', required=True)
            sub.add_argument('--evidence-sha256', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'build':
        print(json.dumps(stream.build(args.run, args.reference, args.inventory), sort_keys=True, allow_nan=False))
    elif args.action in ('replay', 'audit-stop'):
        reader = replay if args.action == 'replay' else audit_stop
        result = reader(args.run, args.journal_sha256)
        need(args.evidence_sha256 == result['evidence_sha256'], 'changed scale evidence')
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    else:
        run_once(args)


if __name__ == '__main__':
    main()
