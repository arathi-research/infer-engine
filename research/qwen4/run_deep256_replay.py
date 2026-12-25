#!/usr/bin/env python3
"""Freeze a build-local replay offline. Only --execute admits one guarded bracket."""
import argparse
import http.client
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile

import deep256_host as h
from deep256_host import guard, need, now, save
import deep256_panel as panel
import deep256_prefix as prefix
import deep256_replay as replay
import deep256_replay_fixture as fixture
import deep256_traces as traces
import deep256_worker as worker
import deep256_worker_build as build
import deep256_worker_state as state
import run_deep256 as runner
import run_deep256_repeat as repeat_runner
GPU = 'NVIDIA GeForce RTX 3090'
SECONDS, RECOVERY = 1200, 180


def _assets(control):
    parent = repeat_runner.parent_path()
    # Follow the same authenticated chain as epoch 28. Reuse its large weight
    # hashes only for unchanged device/inode/size/mtime, not by filename.
    need(guard.sha(parent/'plan.json') == control['previous'], 'unrecognized asset plan')
    mid = guard.load(parent/'plan.json')['parent']
    path = parent/'manifest.json'
    manifest = guard.load(path)
    cfg = control['cfg']
    need(path.samefile(parent/'configs'/(mid+'.json')) and runner.digest(manifest) == mid
         and manifest['cfg'] == cfg == h.control() and not cfg['extra_env'] and cfg['parallel'] == 1
         and not cfg['auto_strata_prefix'] and cfg['model_name'] == h.MODEL
         and guard.sha(Path(cfg['exe'])) == control['binary'], 'adaptive solo control drift')
    release = guard.BASE/'picker-qwen4-metrics-v1/release.json'
    need(guard.sha(release) == control['release'], 'metrics release drift')
    paths = {release, Path(cfg['exe']), Path(runner.arg(cfg, 'native')), Path(runner.arg(cfg, 'ple-gguf'))}
    paths.update(h.APP/'scripts'/name for name in guard.load(release)['files'])
    for key in ('pack', 'mtp'):
        base = Path(runner.arg(cfg, key))
        paths.update(p for p in base.rglob('*') if p.is_file())
    terminal = Path(cfg['cwd'])
    paths.update(terminal/'tools'/name for name in ('strata_tokenizer.py', 'gguf_reader.py'))
    paths.update(p for p in (terminal/'serve').rglob('*.py') if not p.name.startswith('test_'))
    files = {}
    for p in paths:
        info = manifest['files'][str(p)]
        need(runner.stamp(p) == info['stamp'], 'historical asset drift')
        files[str(p)] = dict(info, ctime=p.stat().st_ctime_ns)
    return files


def freeze(run):
    compiled = build.verify(run)
    need(worker.receipt(run/'build.json') == compiled, 'unrecognized worker build')
    control = fixture._plan(fixture.plan_path().read_bytes(), fixture.PLAN_SHA256)
    files = _assets(control)
    # The build binds the C++ sources, archives, flags and compiler. Also bind
    # the Python producer/consumer and the actual guard and launch helpers.
    paths = [Path(m.__file__) for m in (h, guard, h.hr, h.native, h.picker_paging, h.coord, h.rt,
             panel, panel.panel, prefix, replay, fixture, traces, worker, state, runner)]
    paths += [Path(__file__).resolve(), h.R/'deep256_repeat.py', h.native._PYTHON, Path(sys.executable),
              run/'build.json', run/'build/strata']
    for p in paths:
        files[str(p)] = dict(sha256=guard.sha(p), stamp=runner.stamp(p), ctime=p.stat().st_ctime_ns)
    need(files[str(run/'build/strata')]['sha256'] == compiled['binary'], 'worker binary changed')
    frozen = fixture.load_fixture()
    f = panel.fixtures()
    original, = [b for name, b, _ in prefix.branches(f) if name == 'branch-b']
    body = panel._body(original['messages'], 64)
    need(body == dict(original, cache_prompt=False, strata_checkpoint=False) and body['seed'] == 173
         and body['temperature'] == 0 and f.render(body) == frozen.render, 'branch B request drift')
    recipe = dict(cfg=control['cfg'], binary=control['binary'], files=files, gpu=GPU,
                  request=panel.digest(body), predecessor=fixture.PLAN_SHA256)
    identity = dict(build=compiled['build'], recipe=panel.digest(recipe), fixture=frozen.fixture_sha256)
    order = {'epoch31': replay._ORDER, 'epoch33': replay.CUT_ORDER,
             'epoch35': replay.ROUTE_ORDER, 'epoch37': replay.PROBE_ORDER}[run.name.partition('-')[0]]
    plan = dict(run=str(run), inode=run.stat().st_ino, order=list(order), identity=identity,
                recipe=recipe, binary=compiled['binary'], seconds=SECONDS, recovery=RECOVERY)
    return plan, frozen, body


def offline(run, plan, frozen):
    for arm in plan['order']:
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            directory = Path(tmp)
            identity = plan['identity']
            worker.prepare(directory, arm, frozen, identity['build'], identity['recipe'], secrets.token_hex(32))
            env = dict(PATH='/usr/bin:/bin', HOME=tmp, CUDA_VISIBLE_DEVICES='', CUDA_CACHE_DISABLE='1',
                       LD_LIBRARY_PATH=':'.join(plan['recipe']['cfg']['lib_dirs']), STRATA_REPLAY31_DIR=tmp)
            p = subprocess.run([run/'build/strata', '--replay31-check'], cwd=directory, env=env,
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=15)
            need(p.returncode == 0 and p.stdout == f'replay31 ready {arm}\n'.encode() and not p.stderr
                 and set(directory.iterdir()) == {directory/'input.txt'}, 'linked worker check failed')
    save(run/'plan.json', plan)
    print('Prepared:', panel.digest(plan))


def device():
    line = guard.cmd('nvidia-smi', '--query-gpu=index,name,uuid,pci.bus_id,driver_version',
                     '--format=csv,noheader,nounits').strip()
    index, name, uuid, bus, driver = (v.strip() for v in line.split(','))
    need(index == '0' and name == GPU and uuid.startswith('GPU-') and bus and driver, 'wrong device')
    return dict(name=name, uuid=uuid, bus=bus, driver=driver)


def budget(deadline):
    need(not h.cancelled.is_set() and now() < deadline and shutil.disk_usage(h.D).free >= 16 << 30,
         'interrupted, out of time or below disk reserve')


def unchanged(run, plan):
    need(panel.digest(worker.receipt(run/'plan.json')) == panel.digest(plan), 'replay plan drift')
    for path, data in plan['recipe']['files'].items():
        p = Path(path)
        need(runner.stamp(p) == data['stamp'] and p.stat().st_ctime_ns == data['ctime'], 'frozen input drift')


def measure(run, work, arm, plan, frozen, body, launches, gpu, deadline):
    budget(deadline)
    unchanged(run, plan)
    folder = work/arm
    folder.mkdir(mode=0o700)
    directory = folder/'native'
    directory.mkdir(mode=0o700)
    identity = plan['identity']
    nonce = secrets.token_hex(32)
    need(all(previous['worker'] != nonce for previous in launches), 'reused worker identity')
    worker.prepare(directory, arm, frozen, identity['build'], identity['recipe'], nonce)
    source = worker.input_sha(directory)
    cfg = dict(plan['recipe']['cfg'], exe=str(run/'build/strata'), extra_env={worker.ENV: str(directory)})
    save(folder/'config.json', dict(cfg=cfg, identity=identity, worker=nonce, input_sha256=source))
    h.coord.set_gpu_state('running', arm, run.name, 'deep256')
    h.record(run, 'launch', arm=arm)
    with h.private_trial(folder, cfg, plan['binary']) as (mon, key, startup):
        effective = worker.receipt(folder/'effective.json')
        launch = worker.launch(effective, mon.owner, cfg, plan['binary'], directory, launches)
        pid = launch['pid']
        ticks = guard.procstat(pid)[0]
        need(worker.receipt(folder/'owner.json') == mon.owner and device() == gpu and mon.paging.peak == 0
             and set(directory.iterdir()) == {directory/'input.txt'} and worker.input_sha(directory) == source,
             'unbound or nonfresh worker')
        launch.update(start_ticks=ticks, worker=nonce, gpu=gpu, startup_s=startup, input_sha256=source)
        save(folder/'launch.json', launch)
        budget(deadline)
        stream = worker.transport(mon, key, body)
        save(folder/'stream.json', dict(rejected=stream is None, response=stream))
        need(guard.procstat(pid)[0] == ticks, 'worker replaced during request')
    # No receipt may attest safe=True until the generation drains, including
    # the controlled R error. Recheck the tail written after Monitor.stop().
    safety = worker.receipt(folder/'safety.json')
    need(worker.receipt(folder/'end.json') == effective and traces.released(folder)
         and next(traces.rows(folder/'release.jsonl'))['owner'] == mon.owner
         and not guard.FLAGS.search((folder/'engine.log').read_bytes()), 'missing clean worker release')
    worker.released(mon, safety, traces.rows(folder/'resources.jsonl'), pid)
    budget(deadline)
    unchanged(run, plan)
    need(worker.input_sha(directory) == source, 'arm input changed')
    observations = worker.observations(directory, arm, stream)
    if tuple(plan['order']) == replay.PROBE_ORDER:
        replay.require_batch(observations)
    if arm in ('S1', 'R', 'S2'):
        digest = state.validate_capture(directory, arm)
        if tuple(plan['order']) == replay.CUT_ORDER:
            observations['capture'] = digest
    row = dict(identity, arm=arm, worker=nonce, safe=True, **observations)
    save(folder/'observations.json', row)
    launches.append(launch)
    return row


def execute(run, plan, frozen, body):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: h.cancelled.set())
    unchanged(run, plan)
    work = run/'comparison'
    work.mkdir(mode=0o700)  # one attempt, including interrupted and refused admissions
    start = now()
    deadline = start + SECONDS - RECOVERY
    budget(deadline)
    stock = plan['recipe']
    with guard.locks():
        before, owner = h.admit()
        h.attest(before, stock['cfg'], stock['binary'])
        gpu = device()
        need(guard.load(h.coord.COORD_PATH)['gpu_lane']['state'] == 'idle', 'GPU lane unavailable')
        save(work/'device.json', gpu)
    rows, launches = [], []
    budget(deadline)
    with h.window(run, work):
        need(worker.receipt(work/'before.json') == owner, 'admitted generation drift')
        for arm in plan['order']:
            row = measure(run, work, arm, plan, frozen, body, launches, gpu, deadline)
            rows.append(row)
            if 'difference' in row:
                break
    with guard.locks():
        after, restored = h.admit()
        need(restored == worker.receipt(work/'restored.json') and restored['boot'] == owner['boot']
             and restored['invocation'] != owner['invocation'] and device() == gpu
             and guard.load(h.coord.COORD_PATH)['gpu_lane']['state'] == 'idle', 'recovery drift')
        h.attest(after, stock['cfg'], stock['binary'])
        need(all(after[k] == before[k] for k in h.picker_paging.COUNTERS), 'paging or OOM during bracket')
        save(work/'recovery.json', dict(owner=restored, counters={k: after[k] for k in h.picker_paging.COUNTERS}))
    elapsed = now() - start
    budget(start + SECONDS)
    unchanged(run, plan)
    for row, launch in zip(rows, launches, strict=True):
        folder = work/row['arm']
        need(worker.receipt(folder/'launch.json') == launch
             and worker.input_sha(folder/'native') == launch['input_sha256'], 'worker evidence drift')
    direct = 'difference' in rows[-1]
    order = tuple(plan['order'])
    if not direct and order == replay._ORDER:
        split = state.split_observations({arm: work/arm/'native' for arm in ('S1', 'R', 'S2')})
        for row in rows:
            if row['arm'] in split:
                row.update(split[row['arm']])
    save(work/'private.json', rows)
    grades = {replay.CUT_ORDER: replay.cut_decision, replay.ROUTE_ORDER: replay.route_decision,
              replay.PROBE_ORDER: replay.probe_decision}
    if order in grades:
        f = panel.fixtures()
        expected, = [answer for name, _, answer in prefix.branches(f) if name == 'branch-b']
        result = grades[order](rows, decode=f.tok.decode, expected=expected, **plan['identity'])
    elif direct:
        result = replay.early_stop(rows[-1], **plan['identity'])
    else:
        result = replay.decision(rows, **plan['identity'])
    safety = [worker.receipt(work/row['arm']/'safety.json') for row in rows]
    result.update(scope='build-local', deployment=False, restored=True, elapsed_s=elapsed,
                  gpu_free_min_mib=min(s['gpu_free_min_mib'] for s in safety),
                  mem_available_min=min(s['mem_available_min'] for s in safety),
                  paging_peak=max(s['paging_peak'] for s in safety))
    need(not h.cancelled.is_set(), 'campaign interrupted')
    save(run/'decision.json', result)
    print(json.dumps(result, sort_keys=True))
    return 0 if result['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('run', type=Path)
    parser.add_argument('--execute', action='store_true', help='separately authorized exclusive GPU handoff')
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run
    build.validate_run(run)
    expected = {'build', 'build.json'}
    if args.execute:
        expected.add('plan.json')
    need({p.name for p in run.iterdir()} == expected and shutil.disk_usage(run).free >= 17 << 30,
         'nonfresh run, missing freeze or insufficient disk')
    plan, frozen, body = freeze(run)
    if args.execute:
        return execute(run, plan, frozen, body)
    offline(run, plan, frozen)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, LookupError, TypeError, ImportError, RuntimeError, panel.Invalid,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        raise SystemExit('replay blocked: ' + type(error).__name__) from None
