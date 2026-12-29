#!/usr/bin/env python3
"""Freeze first; only --execute can consume a bounded public research window."""
import argparse
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import deep256_host as h
from deep256_host import guard, need, save
import deep256_bounds as roof
import deep256_campaign_guard as policy
from deep256_campaign_profile import Profile
from deep256_campaign_window import Window
import deep256_panel as panel
import deep256_prefix_audit as audit
import deep256_repairs as repairs
import deep256_retry_manifest as pins
import gpu_data_root
import run_deep256 as runner
from run_deep256_repairs import budget

ROOT = h.R.parents[1]
# Only import reviewed handlers delivered in this checkout. A track name is
# not a historical epoch number or a user-supplied Python import path.
MODULES = {'avx-prefetch': 'avx', 'cuda-down': 'device', 'effort': 'effort', 'mixed-prefix': 'prefix',
           'cpu-overlap': 'overlap', 'duo': 'width', 'quad': 'width', policy.STUDY: 'mtp',
           **dict.fromkeys(policy.POLICY_CAPS, 'policy'), policy.CAPTURE: 'capture', policy.MINIMUM: 'policy',
           policy.FRONTIER: 'frontier', policy.ARITHMETIC: 'arithmetic', policy.TRACE: 'trace',
           policy.FUSED: 'matrix', policy.DENSE: 'matrix'}


def _git(*args):
    return subprocess.check_output(['git', '-C', ROOT, *args], text=True, timeout=10).strip()


def revision(issue, track, *, after_paging=None):
    suffix = '-live' if after_paging else ''
    need(_git('branch', '--show-current') == f'epoch/{issue}-{track}{suffix}' and
         not _git('status', '--porcelain', '--untracked-files=all'), 'unapproved branch or dirty experiment')
    return _git('rev-parse', 'HEAD')


def _stamp(path):
    st = path.stat()
    return [str(path.resolve(strict=True)), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _bind(path):
    before = _stamp(path)
    sha = guard.sha(path)
    need(before == _stamp(path), 'input changed during checksum')
    return dict(stamp=before, sha=sha)


def inputs(cfg, trial, run):
    files = {pins.RELEASE, Path(sys.executable), h.native._PYTHON, Path(cfg['exe']), Path('/usr/bin/systemd-run'),
             Path('/usr/bin/bwrap'), Path('/usr/bin/python3'), h.S/'build/helpfix/relink.sh',
             h.S/'build/helpfix/help-format.patch', h.S/'repo/terminal/tools/gguf_reader.py',
             h.S/'repo/terminal/tools/strata_tokenizer.py', h.APP/'scripts/switch-engine.sh', h.APP/'scripts/picker_library.py',
             h.guard.BASE/'picker-iq3-v1/deploy.py', h.R/'repair_checks/check.py'}
    files.update(Path.home()/'dev/infer-deploy/bin'/f for f in ('status', 'verify-sealed-sync'))
    for name in guard.load(pins.RELEASE)['files']:
        files.add(h.APP/'scripts'/name)
    for root in (h.R, h.SRC, panel.TERMINAL/'serve', panel.TERMINAL/'strata_control'):
        files.update(root.rglob('*.py'))
    for mod in (h.coord, h.guard, h.rt, h.native, h.hr, h.picker_paging, repairs.SANDBOX):
        files.add(Path(mod.__file__))
    for name in ('libcublas.so.12', 'libcudart.so.12', 'libcublasLt.so.12'):
        files.add(Path(cfg['lib_dirs'][0])/name)
    for key in ('native', 'ple-gguf', 'expert-profile'):
        files.add(Path(runner.arg(cfg, key)))
    for folder in (runner.arg(cfg, 'pack'), runner.arg(cfg, 'mtp'), runner.arg(trial, 'mtp')):
        files.update(p for p in Path(folder).rglob('*') if p.is_file() and p.suffix != '.pyc')
    files.update(p for p in run.rglob('*') if p.is_file() and p != run/'plan.json')
    return {str(p): _bind(p) for p in sorted(files)}


def revalidate(plan):
    need(revision(plan['issue'], plan['track'], after_paging=plan.get('after_paging')) == plan['commit'],
         'experiment revision drift')
    for path, binding in plan['inputs'].items():
        need(_stamp(Path(path)) == binding['stamp'], 'frozen input drift')
    need(h.rt.picker_authority(h.MODEL) == h.OLD and guard.sha(Path(plan['cfg']['exe'])) == plan['binary'],
         'authority or binary changed')
    if plan['track'] == policy.TRACE:
        import deep256_campaign_trace as trace
        trace.verify(plan)
    elif MODULES.get(plan['track']) == 'matrix':
        import deep256_campaign_matrix as matrix
        matrix.verify(plan)
    elif plan['track'] in policy.PROJECTIONS:
        import deep256_campaign_scale as scale
        scale.verify(plan)
    elif plan['track'] == policy.ENGINE:
        import deep256_campaign_engine as engine
        engine.verify(plan)
    elif plan['track'] == policy.REVISION:
        import deep256_campaign_revision as revision_panel
        revision_panel.verify(plan)
    elif plan['track'] == policy.HARD:
        import deep256_campaign_hard as hard
        hard.verify(plan)
    elif plan['track'] == policy.ARENA:
        import deep256_campaign_arena as arena
        arena.verify(plan)
    elif plan['track'] == policy.PROJECT:
        import deep256_campaign_project as project
        project.verify(plan)
    elif plan['track'] == policy.MATCHED:
        import deep256_campaign_matched as matched
        matched.verify(plan)
    elif plan['track'] in policy.VERIFIER_TRACKS:
        from deep256_campaign_verifier import STUDIES
        STUDIES[plan['track']].verify(plan)


def freeze(run, issue, track, directory, handler, *, after_paging=None, history=()):
    import deep256_campaign as common

    need(not any(k.startswith(('STRATA_', 'QWEN4_')) for k in os.environ) and
         os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'clear inherited experiment settings')
    need(not (run/'comparison').exists() and not (run/'decision.json').exists(), 'run already consumed')
    source = revision(issue, track, after_paging=after_paging)
    budget(h.now()+policy.limit(track))
    cfg = h.control()
    need(h.rt.picker_authority(h.MODEL) == h.OLD and guard.sha(pins.RELEASE) == pins.RELEASE_SHA
         and h.native.qwen4_strata_selected_arm(h.MODEL) == 'mtp1-sp4-kvk8v4-vr2048-pw13-pleram', 'stock drift')
    for name, binding in guard.load(pins.RELEASE)['files'].items():
        need(guard.sha(h.APP/'scripts'/name) == binding['sha256'], 'sealed script drift')
    need(Path(h.coord.__file__) == h.D/'coord.py' and Path(h.rt.__file__) == h.APP/'scripts/quality-runtime.py',
         'unexpected private helper')
    fixtures = panel.fixtures()
    checks = repairs.preflight(expanded=True)
    independent = audit.preflight()
    need(len(checks['tasks']) == 16 and len(independent) == 10, 'incomplete grading controls')
    cases = common.manifest(fixtures)
    if track in policy.CHAIN_CAPS:
        need(after_paging and history, 'policy study needs the verified chain')
        spec = handler.prepare(cfg, run, track)
        spec['parent'] = guard.sha(directory/(history[-1]+'.jsonl'))
        if track == policy.FRONTIER:
            handler.tokens(fixtures, cases[0])
    elif track == policy.STUDY:
        need(after_paging, 'stability needs the reviewed handoff')
        spec = handler.prepare(cfg)
        spec['parent'] = guard.sha(directory/'remainder.jsonl')
    elif track in policy.ENGINE_CAPS:
        spec = handler.prepare(cfg, run, fixtures)
    else:
        spec = handler.prepare(run, track, fixtures)
    profile = Profile[spec['profile']]
    trial = spec.get('trial', cfg)
    if track == policy.MATCHED:
        import deep256_matched_loader as loader
        need(issue == 168 and trial == loader.pair(cfg)[1], 'unapproved allocator override')
    else:
        need(not cfg['extra_env'] and not trial['extra_env'] and
             (trial['exe'] == cfg['exe'] or track in (policy.TRACE, *policy.ENGINE_CAPS) and
              trial == handler.trial(cfg, run)), 'non-control trial base')
    files = inputs(cfg, trial, run)
    if track in (policy.ARITHMETIC, *policy.MATRIX_CAPS, *policy.PROJECTIONS, *policy.ENGINE_CAPS):
        for path in handler.native_inputs(run):
            files[str(path)] = _bind(path)
    binary = files[cfg['exe']]['sha']
    need(files[runner.arg(cfg, 'native')]['sha'] == '2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7'
         and files[runner.arg(cfg, 'ple-gguf')]['sha'] == '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4',
         'unverified native weights')
    unit = type('Trial', (), {'LOCAL_UNIT': 'deep256-<nonce>.service'})
    command = list(map(str, h.launch_args(unit, trial, run/'comparison', run/'comparison/private.json', campaign=True)))
    plan = dict(issue=issue, track=track, run=str(run), campaign=str(directory), commit=source,
                seconds=policy.limit(track), recovery=policy.RESERVE, seed=173, cases=cases,
                profile=profile.name, cfg=cfg, trial=trial, binary=binary, inputs=files, release=pins.RELEASE_SHA,
                geometry=roof.geometry(panel.TERMINAL, cfg), fixtures=fixtures.digest, controls=checks,
                independent=independent, paging=h.picker_paging.POLICY_DIGEST, command=command,
                argv=profile.argv(trial), stock_argv=Profile.SOLO.argv(cfg), spec=spec,
                minimum_s=spec['minimum_s'], arm_s=spec['arm_s'])
    if track in (*policy.PROJECTIONS, *policy.ENGINE_CAPS):
        need(not after_paging and not history and directory == run, 'one-shot ticket cannot inherit a campaign')
        if track in policy.ENGINE_CAPS:
            from deep256_engine_ticket import permit
            grant = permit(run, handler.build)
        else:
            grant = handler.permit(run)
        plan['predecessor'] = grant['predecessor']
    if after_paging:
        from deep256_campaign_handoff import predecessor
        plan['after_paging'] = after_paging
        plan['predecessor'] = predecessor(directory, history=history)
        records = ['paging-review.json', 'cuda-stop.log']
        if track == policy.STUDY or history:
            records.extend(('remainder.jsonl', 'ledger.jsonl', 'start.json'))
        for name in history:
            records.extend((name+'.json', name+'.jsonl'))
        for name in records:
            plan['inputs'][str(directory/name)] = _bind(directory/name)
    need(0 <= plan['arm_s'] <= plan['minimum_s'], 'invalid phase bounds')
    revalidate(plan)
    return json.loads(json.dumps(plan, allow_nan=False)), fixtures


def launch(run, plan, fixtures, ledger, handler):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: h.cancelled.set())
    revalidate(plan)
    need(plan['minimum_s'] < plan['seconds']-plan['recovery'], 'minimum useful bracket will not fit')
    window = Window(run, plan, ledger)
    result = handler.execute(window, fixtures, lambda: revalidate(plan))
    save(run/'decision.json', dict(plan=policy.digest(plan), result=result, deployment=False,
                                   charged_s=ledger.used, remaining_s=ledger.total-ledger.used))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--init', action='store_true')
    mode.add_argument('--review-paging', metavar='LEDGER_SHA256',
                      help='seal one operator-reviewed remainder against the prior CUDA run')
    mode.add_argument('--after-paging', metavar='LEDGER_SHA256',
                      help='use the reviewed remainder, preserving the original charges and expiry')
    mode.add_argument('--source-digest', metavar='SHA256',
                      help='published input fingerprint for an offline retry-route replay')
    parser.add_argument('--stability-parent', metavar='SHA256',
                        help='bind the one stability window to the published remainder fingerprint')
    parser.add_argument('--policy-parent', metavar='SHA256',
                        help='bind a policy bracket to the last completed single-window journal')
    parser.add_argument('--issue', type=int)
    parser.add_argument('--track', choices=(*MODULES, 'combined', 'retry-route'))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    gpu_data_root.require_shared_data_root()
    run = Path(args.run)
    need(str(run) == args.run and str(h.D.parent.parent) == os.environ['INFER_DATA_DIR'], 'non-canonical root or run')
    policy_trial = args.track in policy.CHAIN_CAPS
    chained = args.track == policy.STUDY or policy_trial
    need(chained == (args.stability_parent is not None) and
         (not chained or (args.after_paging and args.stability_parent)) and
         policy_trial == (args.policy_parent is not None), 'wrong campaign ledger fingerprints')
    if args.init:
        need(args.issue is None and args.track is None and not args.execute, '--init takes only a campaign directory')
        with policy.locked(run, h.D, h.rt.boot_id(), init=True):
            print('Initialized one bounded campaign.')
        return
    if args.track == 'retry-route' or args.source_digest is not None:
        need(args.track == 'retry-route' and args.source_digest and args.issue and args.issue > 0
             and not args.execute, 'retry-route requires an offline source digest, never execution')
        from deep256_campaign_routing import analyze
        policy.private(run, h.D, args.issue)
        code = revision(args.issue, args.track)
        report = analyze(run, h.D, args.source_digest, panel.fixtures())
        save(run/'offline.json', dict(issue=args.issue, track=args.track, revision=code, **report))
        print('Offline retry routing:', 'screen lead' if report['screen'] else 'retain; no live claim')
        return
    directory = Path(os.environ['DEEP256_CAMPAIGN_DIR'])
    if args.review_paging is not None:
        from deep256_campaign_window import operator, stock
        need(args.issue is None and args.track is None and not args.execute, 'separate paging review required')
        policy.owned(run, mode=0o700, directory=True)
        policy.owned(run/'plan.json', mode=0o400)
        prior = guard.load(run/'plan.json')
        policy.private(run, h.D, prior['issue'])
        need(prior['campaign'] == str(directory) and prior['run'] == str(run)
             and prior['track'] == 'cuda-down', 'wrong prior diagnostic')
        operator()
        with guard.locks(shared_switch=False):
            policy.Lane(h.coord, run, h.MODEL).check(idle=True)
            need(stock(prior) == guard.load(run/'comparison/restored.json'), 'reviewed generation changed')
        with policy.locked(directory, h.D, h.rt.boot_id(), after_paging=args.review_paging, review=run) as ledger:
            print(f'Review sealed; prior charge {ledger.used:.3f} s, no live reservation.')
        return
    need(args.issue and args.issue > 0 and args.track, 'positive --issue and --track required')
    policy.private(run, h.D, args.issue)
    if args.track == 'combined':
        # Neither the stopped nor the reviewed ledger authorizes a live pair.
        need(not args.execute, 'no authorized live combination')
        import deep256_campaign_combined as combined
        code = revision(args.issue, args.track, after_paging=args.after_paging)
        combined.review(run, directory, args.issue, code, after_paging=args.after_paging)
        return
    with policy.locked(directory, h.D, h.rt.boot_id(), after_paging=args.after_paging) as ledger:
        history = ()
        if chained:
            policy.stability_ledger(ledger, args.stability_parent)
        if policy_trial:
            history = policy.policy_ledger(ledger, args.track, args.policy_parent)
        need(args.issue not in ledger.issues and args.track not in ledger.tracks, 'issue or track consumed')
        name = 'deep256_campaign_'+MODULES[args.track]
        module = h.R/(name+'.py')
        need(module.is_file() and module.resolve() == module, 'track not available at this revision')
        handler = importlib.import_module(name)
        need(Path(handler.__file__) == module, 'wrong experiment module')
        path = run/'plan.json'
        if args.execute:
            policy.owned(path, mode=0o400)
        else:
            need(not path.exists(), 'run already frozen')
        plan, fixtures = freeze(run, args.issue, args.track, directory, handler,
                                after_paging=args.after_paging, history=history)
        if chained:
            parent = args.policy_parent if policy_trial else args.stability_parent
            need(plan['spec']['parent'] == parent, 'journal changed during freeze')
        if not args.execute:
            save(path, plan)
            print('Frozen:', policy.digest(plan))
            return
        need(policy.digest(guard.load(path)) == policy.digest(plan), 'plan or input drift')
        launch(run, plan, fixtures, ledger, handler)


if __name__ == '__main__':
    main()
