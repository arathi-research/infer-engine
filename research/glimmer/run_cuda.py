"""One short-work bracket followed by independent full-context probes. Never deploy a candidate."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import sys
import time

from bridge import bridge
from context_probe import run_lanes
from gpu_evidence import summarize
from gpu_result import CONTROLS, PROFILES, compare, markdown
from gpu_worker import UnsupportedProfile, worker
from omp_wave import run_wave
from qwen_wave import run_control
import runtime

# deep256_panel checks that 'panel' resolves to the Qwen reference, not Glimmer's AST grader.
RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RESEARCH/'qwen4'), str(RESEARCH)]
from glimmer.panel import run_panel
import deep256_campaign_guard as guard
from deep256_campaign_profile import Profile
import deep256_host as h
from deep256_campaign_window import Window, operator, stock
import deep256_agent_qwen as qwen
import deep256_isolation as isolation
import deep256_traces as traces
import native_headroom
import run_native_smoke as smoke
from deep256_retry_manifest import RELEASE, RELEASE_SHA

ISSUE, TRACK = 233, guard.GLIMMER_CUDA
CAP = guard.limit(TRACK)
WEIGHTS = h.D.parents[1]/'glimmer-trial/weights'
LIB = 'cudart-llama-b13559-bin-ubuntu-cuda-12.8-x64'
DIGESTS = {runtime.TARGET: 'ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91',
           runtime.DRAFT: 'f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2',
           'llama-server': '120794d30a818015521ed1f0022858a465a823bb0127427486e673d04fe419b3',
           'libggml-cuda.so': '4a7455f7ca9cfa269439b9a5962b06bbf570088ce794915eb2a911303ec533bd',
           'libllama-server-impl.so': '864a2af799286d1bec523a8137a4f1d3d31c40e03d2314597ded37439e8358f8'}


class Ledger(guard.Ledger):
    total = CAP

    def __init__(self, run, plan):
        h.need(0 < plan['seconds'] <= CAP, 'invalid Glimmer lease')
        self.caps = {TRACK: plan['seconds']}
        super().__init__(run/(TRACK+'.jsonl'), plan['boot'], [guard.initial(plan['boot'], plan['at'])])
        self.plan = guard.digest(plan)

    def reserve(self, issue, track, plan):
        h.need((issue, track, plan) == (ISSUE, TRACK, self.plan), 'different reservation')
        return self._append('reserve', self.start, issue=issue, track=track, plan=plan, seconds=self.caps[track])


def _stamp(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _select_client(run, *, prepare=False):
    # Both OMP adapters resolve 'omp' via PATH. Never let an update of the
    # interactive installation change the executable between client launches.
    directory = run/'client'
    client = directory/'omp'
    if prepare:
        source = Path(shutil.which('omp')).resolve(strict=True)
        guard.owned(source)
        h.need(not source.stat().st_mode & 0o022, 'untrusted OMP executable')
        directory.mkdir(mode=0o700)
        shutil.copyfile(source, client)
        client.chmod(0o500)
        h.need(h.guard.sha(client) == h.guard.sha(source), 'OMP changed during staging')
    guard.owned(directory, directory=True, mode=0o700)
    guard.owned(client, mode=0o500)
    h.need(list(directory.iterdir()) == [client], 'unexpected executable in private client path')
    os.environ['PATH'] = str(directory) + os.pathsep + os.environ['PATH']
    h.need(shutil.which('omp') == str(client), 'private client not executable')
    return client


def _reviewed(run, manifest, client, driver):
    # One reviewed stop: the shared OMP installation was atomically replaced
    # after control A. Do not admit any other journal or rewrite its outcome.
    keys = ('prepared.json', 'claimed.json', 'plan.json', f'{TRACK}.json', f'{TRACK}.jsonl', 'ledger.jsonl',
            'comparison/paging.json', 'comparison/verified.json', 'comparison/qwen-first/release.jsonl',
            'comparison/qwen-first/safety.json', 'comparison/qwen-first/result.json',
            'comparison/solo/release.jsonl', 'comparison/solo/safety.json', 'comparison/solo/result.json',
            'recovery/pollers.json', 'recovery/stock.json', 'recovery/verified.json')
    proof = guard.digest({name: h.guard.sha(run/name) for name in keys})
    h.need(proof == 'd388061e942720575408f1cecc72c4f569f507c3091cf11519f4a0cf08855a58',
           'unreviewed or incomplete predecessor')
    previous = smoke._sealed(run/'plan.json')
    restored = smoke._sealed(run/'recovery/verified.json')
    h.need(previous['boot'] == h.rt.boot_id() and previous['driver'] == driver and
           previous['inputs'] == manifest['inputs'] and previous['seconds'] == CAP and
           restored['at'] <= guard.clock() < previous['at']+CAP, 'changed device, boot or expired lease')
    pins = dict(previous['inputs'])
    original, = (p for p in pins if Path(p).name == 'omp')
    stamp = _stamp(client)
    digest = h.guard.sha(client)
    h.need(digest == pins.pop(original)['sha'] and _stamp(client) == stamp, 'different OMP snapshot')
    pins[str(client)] = dict(stamp=stamp, sha=digest)
    return dict(manifest, inputs=pins, review=proof, until=previous['at']+CAP), restored


def _pins(cuda):
    import hashlib
    import mmap
    base = cuda/'llama-b13559'
    paths = [WEIGHTS/runtime.TARGET, WEIGHTS/runtime.DRAFT, base/'llama-server',
             *sorted(base.glob('*.so*')), *sorted((cuda/LIB).glob('*.so*')),
             Path(shutil.which('omp')).resolve(strict=True)]
    result = {}
    for path in paths:
        real = path.resolve(strict=True)
        h.need(real.parent == path.parent and real.is_file() and real.stat().st_uid == os.getuid()
               and not real.stat().st_mode & 0o022, 'untrusted runtime file')
        if str(real) in result:
            result[str(path)] = result[str(real)]
            continue
        before = _stamp(real)
        if path.parent == WEIGHTS:
            # Hash through direct reads, not 16 GiB of extra Linux page cache beside live Qwen.
            guard.owned(real, mode=0o400)
            digest = hashlib.sha256()
            fd = os.open(real, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
            try:
                with mmap.mmap(-1, 4 << 20) as buffer:
                    with memoryview(buffer) as data:
                        while n := os.readv(fd, [data]):
                            digest.update(data[:n])
                            if n < len(data):
                                break
                h.need(os.lseek(fd, 0, os.SEEK_CUR) == before[2], 'short direct read')
            finally:
                os.close(fd)
            sha = digest.hexdigest()
        else:
            sha = h.guard.sha(real)
        h.need(before == _stamp(real) and sha == DIGESTS.get(path.name, sha), 'runtime digest drift')
        result[str(path)] = result[str(real)] = dict(stamp=before, sha=sha)
    h.need(set(DIGESTS) <= {Path(p).name for p in result} and (cuda/LIB/'libcudart.so.12').is_file(),
           'incomplete CUDA runtime')
    return result


def _config():
    h.need(shutil.disk_usage(h.D).free >= 16 << 30 and h.guard.sha(RELEASE) == RELEASE_SHA and
           h.native.qwen4_strata_selected_arm(h.MODEL) == smoke.STOCK_ARM, 'disk reserve or stock drift')
    cfg = h.control()
    Profile.SOLO.argv(cfg)
    h.need(h.guard.sha(Path(cfg['exe'])) == smoke.STOCK_SHA, 'unexpected Qwen4 binary')
    for name, spec in h.guard.load(RELEASE)['files'].items():
        h.need(h.guard.sha(h.APP/'scripts'/name) == spec['sha256'], 'sealed control drift')
    return cfg


def _unchanged(manifest):
    for name, pin in manifest['inputs'].items():
        h.need(_stamp(Path(name)) == pin['stamp'], 'staged asset changed')
        if Path(name).name == 'omp':
            h.need(shutil.which('omp') == name, 'unexpected OMP resolution')
    h.need(shutil.disk_usage(h.D).free >= 16 << 30, 'disk reserve')


def _control(win, label):
    plan, arm = win.plan, win.work/label
    win.budget(110)
    win.lane.transition('arm', h.MODEL)
    arm.mkdir()
    h.record(win.run, 'private-control', arm=label)
    _unchanged(plan)
    with h.private_trial(arm, plan['cfg'], plan['binary'], campaign=win) as (mon, key, startup):
        mon.sample_worker(mon.owner, 'ready')
        h.need(not mon.profile_id.slots(mon.slots(key)[2]), 'busy private control')
        work = arm/'omp'
        work.mkdir()
        wave = run_control(h, mon, key, work, timeout=min(360, win.budget(60)-50))
        h.save(arm/'wave.json', wave)
        mon.check()
        h.need(not mon.profile_id.slots(mon.slots(key)[2]), 'control failed to drain')
        mon.sample_worker(mon.owner, 'panel_end')
    effective = h.guard.load(arm/'effective.json')
    h.need(traces.released(arm) and effective == h.guard.load(arm/'end.json') and not (arm/'private.json').exists(),
           'unverified control release')
    qwen._workers(traces.rows(arm/'resources.jsonl'), mon.owner, effective['pid'])
    result = dict(wave=wave, startup_s=startup, safety=_safety(arm))
    h.save(arm/'result.json', result)
    return result


def _safety(arm):
    info = h.guard.load(arm/'safety.json')
    h.need(info['error'] is None and info['gpu_free_min_mib'] >= 1536 and info['mem_available_min'] >= 8 << 30
           and info['peak_cgroup_bytes'] > 0, 'unverified worker floors')
    return info


def _candidate(win, profile, *, long):
    name, width, window, mode = profile
    label = ('ctx-' if long else '') + name
    arm = win.work/label
    arm.mkdir()
    win.lane.transition('arm', 'glimmer-'+name)
    h.record(win.run, 'retention' if long else 'coding', arm=label)
    _unchanged(win.plan)
    cuda = Path(win.plan['cuda'])
    started = h.now()
    timeout = min(win.budget(150)-75, 3600 if long else 540)
    try:
        with worker(h, win.host, arm, cuda/'llama-b13559/llama-server', cuda/LIB, WEIGHTS,
                    slots=width, window=window, mode=mode, timeout=timeout) as post:
            startup = h.now()-started
            win.budget(60)
            if long:
                result = run_lanes(post, slots=width, window=window)
                h.save(arm/'lanes.json', result)
            else:
                work = arm/'omp'
                work.mkdir()
                with bridge(post.sock, peer=post.pid) as (url, key):
                    wave = run_wave(url, 'glimmer', key, work, clients=width, timeout=min(360, win.budget(60)-50))
                h.save(arm/'wave.json', wave)
                rows = runtime._request(post.sock, 'GET', '/slots', None, 5, post.pid)
                runtime._check_slots(rows, width, window, mode)
                events = summarize(arm/'server.log')
                h.save(arm/'omp-slots.json', events)
                panel = run_panel(post, clients=width)
                h.save(arm/'panel.json', panel)
                result = dict(wave=wave, events=events, panel=panel)
    except UnsupportedProfile:
        # Only the worker can distinguish this from a failed launch or a safety abort.
        win.host.check()
        h.unowned(h.rt)
        result = dict(unsupported=True)
    else:
        h.need(traces.released(arm), 'unverified CUDA worker release')
        result.update(safety=_safety(arm), startup_s=startup)
        all_events = summarize(arm/'server.log')
        if long:
            result['events'] = all_events
        else:
            h.save(arm/'all-slots.json', all_events)
    h.save(arm/'result.json', result)
    return result


def _compare(win):
    arms, contexts = {}, {}
    # All named profiles get short-work evidence before any long fill can exhaust the lease.
    by_name = {p[0]: p for p in PROFILES}
    for name in (CONTROLS[0], *by_name, CONTROLS[1]):
        isolation.paused(h)
        h._router_closed()
        if name in CONTROLS:
            arms[name] = _control(win, name)
        else:
            arms[name] = _candidate(win, by_name[name], long=False)
        win.budget()
        win.lane.check()
    h.save(win.work/'bracket.json', arms)
    # The two-window question is the highest priority, followed by solo and quad.
    for name in ('duo', 'solo', 'quad'):
        if 'wave' not in arms[name] or win.budget() < 240:
            continue
        isolation.paused(h)
        h._router_closed()
        probe = _candidate(win, by_name[name], long=True)
        if 'lanes' in probe:
            contexts[name] = probe
        win.lane.check()
    return arms, contexts


def _execute(run, manifest, driver, *, restored=None):
    operator()
    _unchanged(manifest)
    cfg = _config()
    h.need(cfg == manifest['cfg'], 'different production configuration')
    with h.guard.locks(shared_switch=False):
        guard.Lane(h.coord, run, h.MODEL).check(idle=True)
        owner = stock(manifest)
        router = h._router_owner()
        if restored is not None:
            h.need(owner == restored['owner'] and router == restored['router'] and
                   isolation._running(h) == smoke._sealed(run.parent/'recovery/pollers.json')['after'],
                   'different predecessor after reviewed handback')
    boot = h.rt.boot_id()
    h.need(owner['boot'] == boot != manifest['preboot'], 'not a fresh boot')
    quiet = native_headroom.quiet()
    h.save(run/'admission.json', quiet)
    native_headroom.check_quiet(quiet['start'], quiet['end'])
    at = guard.clock()
    seconds = CAP if restored is None else int(manifest['until']-at)
    h.need(900 + guard.RESERVE < seconds <= CAP, 'insufficient reviewed remainder')
    plan = dict(manifest, boot=boot, predecessor=owner, router=router, driver=driver, at=at,
                issue=ISSUE, track=TRACK, minimum_s=900, seconds=seconds, profile=Profile.SOLO.name)
    smoke._durable(run/'plan.json', plan)
    win = Window(run, plan, Ledger(run, plan))
    win.minimum = win.cap = seconds
    recovery = run/'recovery'
    recovery.mkdir()
    error = None
    with isolation.suspend(h, run, recovery, track=TRACK):
        try:
            arms, contexts = win.execute(_compare)
        except BaseException as exc:
            # The observer bracket must return normally even when a model failed.
            error = exc
    if win.restored:
        smoke._recover(h, isolation, operator, win, recovery, plan['at']+seconds)
        h.record(run, 'verified-public-handback')
    if error is not None:
        raise error
    h.need(win.restored and win.pending_unit is None and win.ledger.pending is None and not win.unsafe
           and not h.cancelled.is_set() and (recovery/'verified.json').is_file(), 'missing stock recovery')
    _unchanged(plan)
    decision = compare(arms, contexts, h.guard.load(win.work/'paging.json'), restored=True)
    smoke._durable(run/'decision.json', decision)
    with (run/'summary.md').open('x') as out:
        out.write(markdown(decision, arms, contexts))
    h.record(run, 'complete')


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'execute', 'reviewed'))
    parser.add_argument('run', type=Path)
    parser.add_argument('cuda', type=Path)
    args = parser.parse_args()
    run = args.run
    guard.private(run, h.D, ISSUE)
    guard.owned(args.cuda, directory=True, mode=0o700)
    fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        h.need(list(h.D.glob(f'public-{ISSUE}-????????')) == [run], 'conflicting registration')
        ticket = run/'prepared.json'
        if args.action == 'prepare':
            h.need(not any(run.iterdir()), 'ticket already prepared')
            operator()
            _select_client(run, prepare=True)
            manifest = dict(preboot=h.rt.boot_id(), cuda=str(args.cuda), cfg=_config(), binary=smoke.STOCK_SHA,
                            inputs=_pins(args.cuda), prepared=time.time())
            smoke._durable(ticket, manifest)
            print('Sealed the pre-reboot inputs; no GPU reservation consumed.', flush=True)
            return
        manifest = smoke._sealed(ticket)
        h.need(str(args.cuda) == manifest['cuda'] and h.rt.boot_id() != manifest['preboot'] and
               0 <= time.time()-manifest['prepared'] <= 21600 and guard.clock() <= 1800, 'wrong or expired reboot')
        client = _select_client(run)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: h.cancelled.set())
        driver = h.guard.cmd('nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                             '--format=csv,noheader,nounits', timeout=10).strip().split(', ')
        h.need(len(driver) == 3 and driver[0] == 'NVIDIA GeForce RTX 3090' and int(driver[2]) >= 24000
               and Path('/sys/module/nvidia/version').read_text().strip() == driver[1], 'mismatched NVIDIA driver or GPU')
        restored = None
        if args.action == 'reviewed':
            manifest, restored = _reviewed(run, manifest, client, driver)
            _unchanged(manifest)
            smoke._durable(run/'reviewed.json', manifest)
            run = run/'fixed'
            run.mkdir(mode=0o700)
        smoke._durable(run/'claimed.json', dict(boot=h.rt.boot_id(), ticket=guard.digest(manifest)))
        h.record(run, 'driver-verified', driver=driver)
        _execute(run, manifest, driver, restored=restored)
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
