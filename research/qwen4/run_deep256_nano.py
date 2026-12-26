#!/usr/bin/env python3
"""Freeze or run a private Nano trial or comparison, then hand the GPU back to stock."""
import argparse
from contextlib import closing, suppress
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import stat
import subprocess
import threading
import time

import deep256_host as h
from deep256_host import guard, need, now, save
import deep256_agent_panel as agents
import deep256_nano_guard as nano
import deep256_nano_panel as panel
import deep256_nano_profiles as profiles
import deep256_repairs as repairs
import deep256_retry_manifest as pins
import run_deep256 as runner
from run_deep256_repairs import budget as check_budget, required_path

ROOT = h.D.parent.parent / 'mistral-nano-trial'
BASE_SHA = '4a9c379d39d7b577b98da301f4d5916b21569b8d3aea9720e78df38c3fd3d883'
SECONDS, RECOVERY = 1200, 180
VRAM_FLOOR = 2560
FIXED = {'--host': '127.0.0.1', '--port': '8080', '--alias': panel.MODEL, '-np': '1', '-c': str(panel.CONTEXT),
         '--spec-type': 'draft-mtp', '--spec-draft-n-max': '2', '--spec-draft-sampling': 'greedy', '--temp': '0'}
# Accept tuning, never secondary listeners, config files, remote models or credentials.
SWITCHES = set('''--offline --no-webui --slots --jinja --no-repack --no-mmproj --no-warmup
    --no-context-shift --no-mmap --mmap --no-kv-offload --no-cache-prompt --no-cont-batching
    --spec-draft-cpu-moe --no-perf --metrics -cmoe --cpu-moe'''.split())
VALUES = set('''-m -md -t -tb -b -ub -ngl -ngld -ncmoe -ctk -ctv -fa -ot -otd -fit -lm
    --moe-cache-mib --moe-cache-cpu-share --spec-draft-n-ubatch --reasoning-effort
    --threads --threads-batch --batch-size --ubatch-size --gpu-layers --n-gpu-layers
    --n-cpu-moe --cache-type-k --cache-type-v --flash-attn --fit --fit-target --fit-ctx
    --device --load-mode --lazy-mode --cache-ram --cache-reuse --ctx-checkpoints --poll
    --reasoning-format --reasoning --reasoning-budget --chat-template-kwargs
    --spec-draft-n-min --spec-draft-p-min --spec-draft-n-gpu-layers
    --spec-draft-ngl --spec-draft-ncmoe --spec-draft-ctk --spec-draft-ctv --spec-draft-device
    --draft-min --draft-p-min --top-k --top-p --min-p --seed'''.split())


def arguments(args):
    need(isinstance(args, list) and all(isinstance(a, str) and a and not re.search(r'[\x00-\x1f%$]', a)
                                        for a in args), 'invalid argument list')
    options = {}
    it = iter(args)
    for flag in it:
        need(flag not in options and (flag in FIXED or flag in SWITCHES or flag in VALUES), 'unexpected option')
        value = True if flag in SWITCHES else next(it, None)
        need(value and (value is True or not value.startswith('-') or value == '-1'), 'missing option value')
        options[flag] = value
    need(all(options.get(k) == v for k, v in FIXED.items()), 'wrong listener, alias, slot geometry or greedy MTP-2')
    models = [options[k] for k in ('-m', '-md')]
    need(models[0] != models[1] and all(x.endswith('.gguf') for x in models), 'expected main and draft GGUF')
    return models


def _stamp(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def owned(path):
    st = path.stat()
    need(path.resolve(strict=True) == path and st.st_uid == os.getuid() and stat.S_ISREG(st.st_mode)
         and not st.st_mode & (stat.S_ISUID | stat.S_ISGID), 'unsafe input file')
    return _stamp(st)


def _direct_sha(path, before):
    # Only for the two owned direct-I/O GGUFs. Drop finished ranges during
    # sealing instead of competing with stock for both models' page cache.
    digest = hashlib.sha256()
    block = memoryview(bytearray(1 << 20))
    chunk = 64 << 20
    with path.open('rb', buffering=0) as stream:
        fd = stream.fileno()
        need(_stamp(os.fstat(fd)) == before, 'model changed before checksum')
        advised = total = 0
        while n := stream.readinto(block):
            digest.update(block if n == len(block) else block[:n])
            total += n
            if total-advised >= chunk:
                os.posix_fadvise(fd, advised, chunk, os.POSIX_FADV_DONTNEED)
                advised += chunk
        if total > advised:
            os.posix_fadvise(fd, advised, 0, os.POSIX_FADV_DONTNEED)
        need(total == before[2] and _stamp(os.fstat(fd)) == before, 'model changed during checksum')
    return digest.hexdigest()


def runtime(cfg, *, hash_files=False):
    need(cfg.keys() == {'exe', 'args', 'lib_dirs', 'pins'}, 'unexpected launch fields')
    exe, hashes = cfg['exe'], cfg['pins']
    models = arguments(cfg['args'])
    direct = hash_files and any(flag in cfg['args'] and cfg['args'][cfg['args'].index(flag)+1] == 'dio'
                                for flag in ('-lm', '--load-mode'))
    need(all(p in hashes for p in (exe, *models)) and Path(exe).name == 'llama-server'
         and os.access(exe, os.X_OK), 'missing executable or model pin')
    need(isinstance(cfg['lib_dirs'], list) and cfg['lib_dirs'], 'missing runtime directories')
    dirs = {Path(d) for d in cfg['lib_dirs']}
    files = set(map(Path, hashes))
    for d in dirs:
        need(d.is_relative_to(ROOT) and d.resolve(strict=True) == d and d.stat().st_uid == os.getuid()
             and not re.search(r'[:%$]', str(d)), 'unsafe library directory')
        files.update(p for p in d.iterdir() if re.search(r'\.so(?:\.|$)', p.name))
    stamps = {}
    for p in files:
        target = p.resolve(strict=True)
        need(p.is_relative_to(ROOT) and target.is_relative_to(ROOT) and str(target) in hashes
             and (p == target or (p.parent in dirs and p.is_symlink() and str(p) not in (exe, *models))),
             'unbound runtime artifact')
        if p != target:
            need(hashes.get(str(p), hashes[str(target)]) == hashes[str(target)], 'library alias pin drift')
            stamps[str(p)] = str(target)
        if str(target) in stamps:
            continue
        before = owned(target)
        if hash_files:
            digest = _direct_sha(target, before) if direct and str(target) in models else guard.sha(target)
            need(digest == hashes[str(target)] and before == owned(target), 'runtime checksum drift')
        stamps[str(target)] = before
    with Path(exe).open('rb') as binary:
        need(binary.read(4) == b'\x7fELF', 'expected a native server')
    return stamps


def _epoch(mode):
    return 67 if mode in profiles.MODES67 else 65 if mode else 63


def freeze(run, mode=None):
    path = required_path('DEEP256_NANO_BASE_LAUNCH') if mode else run/'launch.json'
    if mode:
        need(path.is_absolute() and str(path) == os.environ['DEEP256_NANO_BASE_LAUNCH']
             and '..' not in path.parts and path.parent.parent == h.D
             and re.fullmatch(r'epoch63-[a-zA-Z0-9]{8}', path.parent.name)
             and path.name == 'launch.json' and path.resolve() == path,
             'expected canonical epoch 63 launch path')
    stamp = owned(path)
    launch_sha = guard.sha(path)
    if mode:
        need(launch_sha == BASE_SHA, 'unexpected epoch 63 launch')
    launch = guard.load(path)
    need(owned(path) == stamp, 'launch changed while reading')
    artifacts = runtime(launch, hash_files=True)
    need(owned(path) == stamp, 'launch changed while sealing')
    cfg = h.control()
    need(h.rt.picker_authority(h.MODEL) == h.OLD and guard.sha(pins.RELEASE) == pins.RELEASE_SHA
         and h.native.qwen4_strata_selected_arm(h.MODEL) == 'mtp1-sp4-kvk8v4-vr2048-pw13-pleram', 'stock drift')
    for name, binding in guard.load(pins.RELEASE)['files'].items():
        need(guard.sha(h.APP/'scripts'/name) == binding['sha256'], 'sealed script drift')
    sources = [Path(__file__), *(Path(m.__file__) for m in (nano, panel, repairs, h, h.hr, h.native, h.picker_paging,
               h.coord, h.rt, guard, pins, runner, panel.deep, panel.deep.panel)), h.R/'run_deep256_repairs.py']
    sources.append(h.R/'deep256_agent_clients.py')
    epoch = _epoch(mode)
    trial = dict(epoch=epoch)
    if mode:
        sources.extend((Path(agents.__file__), Path(profiles.__file__), h.R/'deep256_agent_qwen.py',
                        h.R/'deep256_traces.py'))
        trial.update(mode=mode, order=list(profiles.arms(mode)), tag=runner.digest([launch_sha, run.name])[:16])
    if epoch == 67:
        sources.append(h.R/'deep256_agent_archive.py')
    expanded = mode == 'expanded'
    if expanded:
        sources.extend((h.R/'deep256_extra_repairs.py', h.R/'deep256_retry.py'))
    return dict(**trial, seconds=SECONDS, recovery=RECOVERY, vram_floor_mib=VRAM_FLOOR,
                launch=launch, launch_sha256=launch_sha,
                artifacts=artifacts, sources={str(p): guard.sha(p) for p in sources},
                repairs=repairs.preflight(expanded=expanded),
                cfg=cfg, binary=guard.sha(Path(cfg['exe'])), release=pins.RELEASE_SHA)


def command(api, cfg, work, private, remaining, *, mode=None, label=None):
    # Only the sealed base goes through runtime(). Derive the launch once,
    # before binding the exact argv and environment for both attestations.
    args, extra = profiles.variant(cfg['args'], mode, label) if mode else (cfg['args'], {})
    env = dict(HOME=str(work), PATH='/usr/bin:/bin', CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               HF_HUB_OFFLINE='1', LD_LIBRARY_PATH=':'.join(cfg['lib_dirs']))
    # chonk.cpp v2.4.2 chonk_launch.py: cached NemoChonk on SM86, RAM experts, no disk streaming.
    # Keep a fixed cache budget instead of borrowing from the reserve.
    env.update(
        LLAMA_CHONK_MOE_PREFETCH='1', LLAMA_MOE_CACHE_STATS='1', LLAMA_MMVQ_MXFP4_REUSE='0',
        LLAMA_DRAFT_GPU_ARGMAX='1', LLAMA_TARGET_GREEDY_ARGMAX='1', LLAMA_CHONK_GRAPH_CACHE='1',
        LLAMA_MOE_CACHE_SPLIT_JOIN='0', LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD='0',
        LLAMA_MOE_CACHE_FILL_CTAS='4', LLAMA_MOE_CACHE_BORROW='0', LLAMA_MOE_CACHE_MAX_IN_GRAPH='32',
        LLAMA_MOE_PREFILL_STREAM='1', LLAMA_MOE_PREFILL_STREAM_SELECTIVE='1',
        LLAMA_NEMOCHONK_GDP3='compact', LLAMA_CHONK_MEGAFUSE='1', LLAMA_CHONK_FILL_OPT='0',
        LLAMA_CHONK_FILL_PRIO='1', LLAMA_MOE_CACHE_EVICT_POLICY='class_lru', LLAMA_MMQ_Q8_1_FP16_SCALE='1',
        LLAMA_MOE_PREFILL_STAGE_OVERLAP='1', LLAMA_CHONK_ROLLBACK_STRIDE='16', LLAMA_CHONK_WIDE_MXFP4='1',
        CHONK_DSA_RADIX_TOPK='1', CHONK_SM120_MXFP4_W4A4='0', CHONK_PP_LAYER_MAJOR='0',
        CHONK_PREFILL_Q8_INT8_TC='0', CHONK_MULTI_SHAPE_GF_CACHE='1', CHONK_ADAPTIVE_MTP_DP='0',
        CHONK_LM_HEAD_2BIT_SCREEN='0', CHONK_GDP3_V4='0', CHONK_GDP_OVERLAP_V2='0',
        CHONK_PP_SINGLE_SWEEP='1', CHONK_PP_SINGLE_SWEEP_GROUPED='1', LLAMA_CHONK_BATCHED_PREFILL='1',
        CHONK_GDP3_MMA='1', CHONK_GDP3_V2='1', CHONK_GDP3_FUSE_CONV_COPY='1', CHONK_GDP3_FUSE_NORM='1',
        CHONK_SWEEP_FUSE_HC='1', CHONK_GDP3_STREAM_OVERLAP='1', CHONK_INDEXER_TC='1',
        CHONK_PP_SPARSE_FA_ALL_TILES='1', CHONK_PP_SPARSE_FA_NCOLS1='4', CHONK_PP_SPARSE_FA_GQA16='1',
        CHONK_PP_DIRECT_TOPK_FA='1', CHONK_DSA_RADIX_TOPK_2PASS='1', CHONK_GDP3_V3='1',
        CHONK_GDP_CONV_FUSE_V2='1', CHONK_SWEEP_SHARED_OVERLAP='1', CHONK_SM120A_MXFP4_TC='0',
        CHONK_PREFILL_Q8_MXFP8_TC='0', CHONK_GDP3_MMA_MODE='exact', CHONK_SM120A_MXFP4_TC_FP4='0',
        CHONK_SWEEP_FULL_TAIL='0',
    )
    env.update(extra)
    properties = ['Type=exec', 'KillMode=control-group', 'Restart=no', 'TimeoutStartSec=20', 'TimeoutStopSec=15',
                  'RuntimeMaxSec='+str(math.ceil(remaining)+15), 'MemoryMax=53G', 'MemorySwapMax=0', 'TasksMax=512',
                  'LimitCORE=0', 'UMask=0077', 'NoNewPrivileges=yes', 'RestrictSUIDSGID=yes', 'RestrictRealtime=yes',
                  'LockPersonality=yes', 'StandardOutput=null', 'StandardError=append:'+str(work/'engine.log')]
    argv = [cfg['exe'], *args, '--api-key-file', str(private)]
    cmd = ['systemd-run', '--user', '--quiet', '--collect', '--no-ask-password', '--expand-environment=no',
           '--unit='+api.LOCAL_UNIT, '--working-directory='+str(work), *('--property='+s for s in properties),
           '/usr/bin/env', '-i', *(k+'='+v for k, v in env.items()), *argv]
    return cmd, argv, env


def attest(mon, plan, argv, env):
    row, owner = h.active(mon.api)
    need(owner == mon.owner, 'trial generation changed')
    nano.worker(row['groups'][owner['group']], owner)
    pid = int(guard.units(owner['unit'])[owner['unit']]['MainPID'])
    need(pid > 1 and row['gpu_pids'] == [pid] and row['listeners'] == {'8080': [pid]}, 'wrong worker')
    proc, cfg = Path('/proc', str(pid)), plan['launch']
    digest = cfg['pins'][cfg['exe']]
    need((proc/'exe').resolve() == Path(cfg['exe']) and guard.sha(proc/'exe') == digest and
         (proc/'cmdline').read_bytes().decode().rstrip('\0').split('\0') == argv, 'server executable or argv drift')
    actual = dict(v.split('=', 1) for v in (proc/'environ').read_bytes().decode().rstrip('\0').split('\0'))
    need(actual == env, 'unexpected server environment')
    sockets = guard.sockets(listener=8080)
    need(len(sockets) == 1 and sockets[0].evidence == 'reported' and str(sockets[0].local[0]) == '127.0.0.1'
         and sockets[0].owners == ((pid, mon.listener['fd']),) and sockets[0].inode == mon.listener['inode']
         and sockets[0].cookie == mon.listener['cookie'], 'listener binding changed')
    need(runtime(cfg) == plan['artifacts'], 'artifact drift')
    with (proc/'maps').open() as maps:
        for line in maps:
            parts = line.split(maxsplit=5)
            if len(parts) == 6 and parts[5].startswith(str(ROOT)+'/'):
                need(parts[5].rstrip() in cfg['pins'], 'unpinned runtime mapping')
    h.same_owner(mon.api.unit_info(owner['unit']), owner)
    proof = dict(pid=pid, sha256=digest, invocation=owner['invocation'], listener=mon.listener)
    if plan.get('mode'):
        # Only the attested comparison settings, never paths, credentials or response text.
        proof['config'] = dict(
            args={flag: argv[i+1] for i, flag in enumerate(argv)
                  if flag in ('-np', '-c', '--moe-cache-mib', '--temp', '--seed') or flag.startswith('--spec-')},
            env={k: v for k, v in env.items() if k.startswith('LLAMA_SPEC_')})
    return proof


def interrupt(sock):
    # Interrupt a blocked read, including a peer trickling data past the absolute deadline.
    with suppress(OSError):  # The response may already have closed the socket.
        sock.shutdown(socket.SHUT_RDWR)


class NanoMonitor(h.Monitor):
    def __init__(self, api, work, cfg, deadline, host):
        super().__init__(api, work, cfg)
        self.deadline = deadline
        self.current = {}
        self.host = host
        host.interrupt = self.abort

    def abort(self):
        with self.lock:
            for sock in self.current.values():
                interrupt(sock)

    def check(self):
        self.host.check()
        super().check()

    def sample_worker(self, owner, phase):
        # The shared monitor checks swap.max/current and OOM but doesn't
        # expose its row. Read only the small cgroup files, not another
        # systemd, GPU or process inventory, for the cumulative counters.
        cg = h.hr.group_stat(owner['group'], owner['invocation'], local_sandbox=True)
        h.append(self.work/'worker.jsonl', phase=phase, end_ns=time.monotonic_ns(), cg=cg)
        nano.worker(cg, owner)

    def budget(self):
        self.check()
        check_budget(self.deadline)
        return self.deadline-now()

    def sample(self):
        super().sample()
        self.budget()
        need(self.minimum >= VRAM_FLOOR and self.available >= 8 << 30, 'Nano memory floor')
        if self.owner:
            self.sample_worker(self.owner, 'tick')

    def watch(self):
        super().watch()
        if self.failure:
            self.abort()

    def request(self, route, key=None, *, body=None, timeout=5, expected=(200,)):
        end = now()+min(timeout, self.budget())
        payload = None if body is None else json.dumps(body, allow_nan=False).encode()
        headers = {'Content-Type': 'application/json', 'Connection': 'close'}
        if key:
            headers['Authorization'] = 'Bearer '+key
        with closing(http.client.HTTPConnection('127.0.0.1', 8080, timeout=min(3, timeout))) as conn:
            # The sampler takes this same lock around its socket inventory.
            # Publish each connection before a sibling can check or connect.
            with self.lock:
                need(len(self.current) < 2, 'too many Nano requests')
                h.clients(self.port)
                self.check()
                need(now() < end, 'request expired before connect')
                conn.connect()
                sock = conn.sock
                port = sock.getsockname()[1]
                need(port not in self.current, 'Nano client port reused')
                self.current[port] = sock
                self.port = frozenset(self.current)
            timer = threading.Timer(end-now(), interrupt, args=(sock,))
            try:
                self.check()
                timer.start()
                sock.settimeout(timeout)
                conn.request('GET' if body is None else 'POST', route, payload, headers)
                with conn.getresponse() as resp:
                    need(resp.status in expected, f'{route}: HTTP {resp.status}')
                    raw = resp.read((8 << 20)+1)
                    need(len(raw) <= 8 << 20, 'oversize server response')
                    result = json.loads(raw) if resp.status == 200 else None
                self.budget()
                need(now() <= end, 'request deadline exceeded')
                return result
            except (OSError, http.client.HTTPException, ValueError):
                # shutdown() may surface as EOF, partial JSON or a socket
                # error. Report the safety failure which caused it instead.
                self.check()
                raise
            finally:
                timer.cancel()
                with self.lock:
                    conn.close()
                    del self.current[port]
                    self.port = frozenset(self.current) if self.current else None


def idle(mon, key, slots, *, context=panel.CONTEXT):
    rows = mon.request('/slots', key)
    need(len(rows) == slots and all(type(row['id']) is int and row['is_processing'] is False for row in rows)
         and {row['id'] for row in rows} == set(range(slots)), 'wrong or busy Nano slots')
    for row in rows:
        ctx = row.get('n_ctx')
        if slots == 1 and ctx is None:
            ctx = mon.request('/props', key)['default_generation_settings']['n_ctx']
        need(type(ctx) is int and ctx == context, 'wrong Nano slot context')
    return context


def ready(mon, end):
    # The HTTP listener can precede both CUDA initialization and model loading.
    while now() < end:
        mon.budget()
        if mon.listener is not None:
            health = mon.request('/health', timeout=3, expected=(200, 503))
            if health is not None:
                need(health['status'] == 'ok', 'unhealthy server')
                return
        time.sleep(.2)
    raise h.Blocked('Nano startup timeout')


def drain(mon, started, argv):
    api = mon.api
    h.hr.assert_switch_lease(h.rt, retained=True)
    h.drain_clients(now()+15)
    end = now()+15
    while True:
        unit = guard.units(api.LOCAL_UNIT)[api.LOCAL_UNIT]
        if unit['ActiveState'] in ('inactive', 'active'):
            break
        need(now() < end, 'unresolved startup or exit')
        time.sleep(.2)
    # Keep taking worker samples during drain, then quiesce the inventory
    # before stopping the unit. The independent host guard stays running.
    mon.done.set()
    mon.thread.join()
    path = mon.work/'release.jsonl'
    if unit['ActiveState'] == 'active':
        if not mon.owner:
            # systemd-run itself may have timed out after starting the unique unit.
            pid = int(unit['MainPID'])
            need(pid > 1 and (Path('/proc', str(pid))/'cmdline').read_bytes().decode().rstrip('\0').split('\0') == argv,
                 'unbound startup process')
            mon.owner = dict(guard.binding(unit), boot=h.rt.boot_id())
        try:
            mon.sample_worker(mon.owner, 'pre_stop')
        finally:
            # Even a failed sample must not strand the trial. release()
            # independently checks lease, boot, invocation and inode.
            h.release(api, mon.owner, path)
        return True
    else:
        h.unowned(api)
        if mon.owner:
            h.settle(api, mon.owner, path, started)
        else:
            # No invocation to attest if exec failed before binding. Never fabricate a stop receipt.
            count, until = 0, now()+30
            while count < 10:
                need(now() < until, 'unbound release failed to settle')
                h.unowned(api)
                h.clients()
                row = h.rt.memory_sample()
                count = h.hr.settle_count(count, row['mem_available_bytes'] >= 52 << 30)
                if count < 10:
                    time.sleep(1)
            save(mon.work/'unbound.json', dict(unit=api.LOCAL_UNIT, inactive=True, clean_samples=count))
        return False


def measure(work, plan, deadline, host, mode, label, tag):
    slots = profiles.slots(label) if mode else 1
    context = profiles.context(mode, label) if mode else panel.CONTEXT
    api, cfg = h.TrialRuntime(), plan['launch']
    h.hr.assert_switch_lease(h.rt, retained=True)
    h._router_closed()
    h.unowned(h.rt)
    h.unowned(api)
    h.clients()
    need(api.unit_info(api.LOCAL_UNIT)['LoadState'] == 'not-found' and runtime(cfg) == plan['artifacts'],
         'unit collision or artifact drift')
    work.mkdir()
    private, key = work/'api-key', secrets.token_urlsafe(32)
    mon = NanoMonitor(api, work, cfg, deadline, host)
    cmd, argv, env = command(api, cfg, work, private, mon.budget(), mode=mode, label=label)
    started = now()
    mon.thread.start()
    try:
        with private.open('x') as out:
            out.write(key+'\n')
        subprocess.run(cmd, check=True, timeout=min(30, mon.budget()), stdin=subprocess.DEVNULL)
        owner = dict(guard.binding(guard.units(api.LOCAL_UNIT)[api.LOCAL_UNIT]), boot=h.rt.boot_id())
        try:
            save(work/'owner.json', owner)
            mon.sample_worker(owner, 'bind')
        finally:
            # Publish to the monitoring thread after the baseline and retain
            # the binding for release even if that first observation failed.
            mon.owner = owner
        ready(mon, min(started+360, deadline))
        effective = attest(mon, plan, argv, env)
        private.unlink()
        mon.request('/v1/chat/completions', body={}, expected=(401,))
        models = mon.request('/v1/models', key)['data']
        need(len(models) == 1 and models[0]['id'] == panel.MODEL, 'unexpected model alias')
        ctx = idle(mon, key, slots, context=context)
        startup = now()-started
        save(work/'effective.json', dict(effective, startup_s=startup, model=panel.MODEL, n_ctx=ctx, authenticated=True))

        def post(path, body, timeout):
            need(path in ('/tokenize', '/apply-template', '/v1/chat/completions') and isinstance(body, dict)
                 and timeout > 0 and math.isfinite(timeout), 'unexpected panel request')
            result = mon.request(path, key, body=body, timeout=timeout)
            need(isinstance(result, dict), 'non-object panel response')
            return result

        def on_case(row):
            h.append(work/'cases.jsonl', **row)

        if mode:
            def chat(body):
                return post(panel.CHAT, body, mon.budget())

            result = agents.run(chat, mon.budget, mode, label, tag, on_case=on_case)
        else:
            result = panel.run(post, mon.budget, on_case=on_case)
        save(work/'panel.json', result)
        idle(mon, key, slots, context=context)
        need(attest(mon, plan, argv, env) == effective, 'server changed during panel')
        mon.budget()
    finally:
        try:
            private.unlink(missing_ok=True)
        finally:
            try:
                stopped = drain(mon, started, argv)
            finally:
                host.interrupt = None
                mon.stop()
    mon.check()
    need(stopped, 'Nano exited before final cgroup sample')
    receipt = dict(panel=result, startup_s=startup, n_ctx=ctx, safety=guard.load(work/'safety.json'))
    if mode:
        receipt.update(slots=slots, config=effective['config'])
    return receipt


def stock(plan):
    h.hr.assert_switch_lease(h.rt, retained=True)
    need(h.coord.get_gpu_state() == 'idle', 'GPU lane not idle')
    row, owner = h.admit()
    h.attest(row, plan['cfg'], plan['binary'])
    return row, owner


def compare(run, work, plan, deadline, host):
    mode = plan.get('mode')
    arms = {}
    for label in plan.get('order', ('nano',)):
        host.check()
        check_budget(deadline)
        trial, model = measure, panel.MODEL
        if profiles.is_qwen(label):
            import deep256_agent_qwen as qwen
            trial, model = qwen.measure, h.MODEL
        h.coord.set_gpu_state('running', model, run.name, 'deep256')
        arm = work/label
        receipt = trial(arm, plan, deadline, host, mode, label, plan.get('tag'))
        if not mode:
            return receipt
        # A later arm can abort the bracket. Preserve completed evidence
        # separately from the decision, which requires verified recovery.
        save(arm/'result.json', receipt)
        arms[label] = receipt
        need(receipt['panel']['complete'], 'incomplete comparison arm')
    return dict(mode=mode, order=plan['order'], arms=arms)


def execute(run, plan):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: h.cancelled.set())
    start = now()
    deadline = start+SECONDS-RECOVERY
    check_budget(deadline)
    work = run/'comparison'
    work.mkdir()
    host = nano.Host(h.pager, h.rt.boot_id)
    host.thread.start()
    try:
        with guard.locks(shared_switch=False):
            _, owner = stock(plan)
        host.check()
        need(owner['boot'] == host.paging.base['boot'], 'stock boot changed')
        try:
            with h.window(run, work):
                need(guard.load(work/'before.json') == owner, 'stock generation drift before handoff')
                result = compare(run, work, plan, deadline, host)
        finally:
            if (work/'restored.json').exists():
                with guard.locks(shared_switch=False):
                    _, restored = stock(plan)
                    need(restored == guard.load(work/'restored.json') and restored['boot'] == owner['boot'] and
                         restored['invocation'] != owner['invocation'], 'recovery drift')
                    save(work/'verified.json', dict(owner=restored, idle=True, elapsed_s=now()-start))
        need((work/'verified.json').exists(), 'missing stock recovery')
    finally:
        paging = host.finish()
        save(work/'paging.json', paging)
    need(not paging['violations'], 'host paging: '+str(paging['violations']))
    check_budget(start+SECONDS)
    save(run/'decision.json', dict(result, host_paging=paging, restored=True, deployment=False, elapsed_s=now()-start))
    print('Completed private trial; restored stock. Receipt:', run/'decision.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--mode', choices=('tune', 'match', 'agents', 'agents8', 'cache', 'mtp4', 'ngram', *profiles.MODES67),
                        help='choose an epoch 65 or 67 comparison; omit for an epoch 63 single trial')
    parser.add_argument('--execute', action='store_true', help='take the exclusive GPU lease for a sealed plan')
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run
    epoch = _epoch(args.mode)
    need(run == run.resolve(strict=True) and run.parent == h.D and re.fullmatch(rf'epoch{epoch}-[a-zA-Z0-9]{{8}}', run.name)
         and run.is_dir() and run.stat().st_uid == os.getuid() == os.geteuid() != 0
         and stat.S_IMODE(run.stat().st_mode) == 0o700, 'private epoch directory')
    check_budget(now()+SECONDS)
    plan = freeze(run, args.mode)
    path = run/'plan.json'
    if not args.execute:
        save(path, plan)
        print('Prepared:', runner.digest(plan))
        return
    owned(path)
    need(stat.S_IMODE(path.stat().st_mode) == 0o400 and runner.digest(plan) == runner.digest(guard.load(path)),
         'plan drift')
    execute(run, plan)


if __name__ == '__main__':
    main()
