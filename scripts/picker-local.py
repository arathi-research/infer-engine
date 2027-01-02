#!/usr/bin/env python3
"""One authenticated, non-boot local model on :8080 under the existing picker lease."""
import argparse
from contextlib import closing, contextmanager
import http.client
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time

from picker_library import (GLIMMER_MODELS, GLIMMER_SPEC, GLIMMER_TARGET,
                            LLAMACPP_MODELS, LOCAL_MODELS, QWEN4_MODELS,
                            QWEN4_STRATA_MODELS, STRATA_LOCAL_MODELS, local_available)

UNIT = 'picker-local.service'
BASE = Path(os.environ['INFER_DATA_DIR']) / 'inference-skill-20261117'
WORK = BASE / 'picker-local-work'
HERE = Path(__file__).resolve().parent
PERMIT_FIELDS = ('target', 'transaction', 'owner', 'observer')


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def runtime():
    spec = importlib.util.spec_from_file_location('picker_local_authority', HERE/'quality-runtime.py')
    rt = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rt
    spec.loader.exec_module(rt)
    return rt


def adapter(model):
    if model == 'hy4-flash' or model.startswith('qwen36-exl3-'):
        import picker_local_hybrid as mod
    else:
        import picker_local_native as mod
    return mod


def preflight(model):
    require(local_available(model), 'local model files missing or incomplete: '+model)
    adapter(model).preflight(model)


def transaction_path(rt):
    tx = Path(os.environ['PICKER_TX'])
    rt.picker_tx_path(tx)
    return tx


def checked_tx(rt, tx, model=None, *, owner=None):
    # The transient worker's parent is the systemd user manager, not the
    # initiating shell. Its one-shot permit identifies the lease owner.
    owner = rt.identity(os.getppid()) if owner is None else owner
    require(rt.alive(owner), 'local switch owner lost')
    rt.handoff.assert_switch_lease(rt, owner_pid=owner['pid'], retained=True)
    beat = rt.handoff.transaction_live(rt, tx, owner=owner)
    require(not (tx/'finish').exists() and (model is None or beat['target'] == model),
            'expired or changed local selection')
    return beat


def work_dir(invocation):
    require(re.fullmatch('[0-9a-f]{32}', invocation), 'missing local generation')
    WORK.mkdir(mode=0o700, exist_ok=True)
    require(WORK.resolve(strict=True)==WORK and WORK.stat().st_uid==os.getuid() and not WORK.stat().st_mode&0o077, 'invalid local scratch')
    return WORK/invocation


def unit_id(rt):
    info = rt.unit_info(UNIT)
    invocation = info.get('InvocationID', '')
    require(info.get('ActiveState') in ('active','activating') and info.get('Transient') == 'yes'
            and re.fullmatch('[0-9a-f]{32}', invocation), 'local transient service not running')
    return invocation


def listener(rt, invocation):
    info = rt.unit_info(UNIT); group = info.get('ControlGroup')
    require(group and info.get('InvocationID') == invocation and info['ActiveState']=='active','local service changed')
    result = rt.command(['ss','-H','-O','-ltnpe','sport = :8080'], timeout=3)
    require(not result.stderr.strip(), 'incomplete local socket inventory')
    sockets = rt.handoff.socket_records(rt, result.stdout)
    for row in sockets:
        g=rt.handoff.procgroup(Path('/proc')/str(row['pid']))
        require(g==group or g.startswith(group+'/'), 'port 8080 does not belong to local worker')
    return bool(sockets)


def response(rt, invocation, path, key, payload=None, timeout=8):
    with closing(http.client.HTTPConnection('127.0.0.1', 8080, timeout=timeout)) as conn:
        conn.connect()
        require(listener(rt, invocation), 'local listener vanished')
        conn.auto_open = False
        headers = {'Content-Type': 'application/json'}
        if key is not None:
            headers['Authorization'] = 'Bearer ' + key
        body = json.dumps(payload).encode() if payload is not None else None
        conn.request('POST' if body is not None else 'GET', path, body=body, headers=headers)
        resp = conn.getresponse()
        data = resp.read((1 << 20) + 1)
        require(len(data) <= 1 << 20, 'oversized local response')
        return resp.status, data


def api(rt, invocation, path, key, payload=None, timeout=8):
    status, data = response(rt, invocation, path, key, payload, timeout)
    require(status == 200, f'local {path} returned HTTP {status}')
    return json.loads(data)


def model_identity(rt, model, invocation, key):
    meta = api(rt, invocation, '/v1/models', key)['data']
    require(isinstance(meta, list) and len(meta) == 1 and meta[0]['id'] == model,
            'local backend model mismatch')
    ctx = LOCAL_MODELS[model]['context']
    if model.startswith('qwen36-exl3-'):
        require(meta[0]['max_model_len'] == ctx, 'incorrect EXL3 context')
    elif model in LLAMACPP_MODELS:
        require(meta[0]['owned_by'] == 'llamacpp' and meta[0]['meta']['n_ctx'] == ctx,
                'incorrect llama.cpp runtime or slot context')
        if model in GLIMMER_MODELS:
            props = api(rt, invocation, '/props', key)
            require(props['build_info'].startswith('b13559-') and props['model_alias'] == model
                    and props['model_path'] == str(GLIMMER_TARGET) and props['is_sleeping'] is False
                    and props['ui'] is False and props['endpoint_slots'] is True
                    and type(props['total_slots']) is int and props['total_slots'] == LOCAL_MODELS[model]['parallel']
                    and props['default_generation_settings']['n_ctx'] == ctx
                    and all(props['modalities'][kind] is False for kind in ('vision', 'video', 'audio')),
                    'incorrect loaded Glimmer recipe')
    else:
        require(meta[0]['status']['value'] == 'loaded' and meta[0]['meta']['n_ctx'] == ctx,
                'local engine not loaded at its advertised context')


def qwen4_invocation_recipe(model, invocation):
    # The outgoing idle check may inherit the *incoming* arm. Only the worker,
    # after checking its one-shot permit, records the arm of this invocation.
    native = adapter(model)
    try:
        arm = (work_dir(invocation) / 'qwen4-arm').read_text(encoding='ascii')
    except FileNotFoundError:
        if model != 'qwen4-35b-a3b':
            raise
        # An already-running v1 worker has no record and can ONLY have one 128K slot.
        arm = 'e4-t13-u256'
    return native.qwen4_recipe(arm, model)


def check_qwen4_slots(rt, model, invocation, key):
    recipe = qwen4_invocation_recipe(model, invocation)
    ctx = recipe.context // recipe.slots
    props = api(rt, invocation, '/props', key)
    # b12977 reports per-slot context in /props, /v1/models and /slots, not total -c.
    require(props['model_alias'] == model and props['is_sleeping'] is False
            and props['total_slots'] == recipe.slots and props['default_generation_settings']['n_ctx'] == ctx
            and all(props['modalities'][kind] is False for kind in ('vision', 'video', 'audio')),
            'incorrect loaded Qwen4 recipe')
    rows = api(rt, invocation, '/slots', key)
    require(isinstance(rows, list) and len(rows) == recipe.slots
            and {s['id'] for s in rows} == set(range(recipe.slots))
            and all(s['n_ctx'] == ctx and s['is_processing'] is False for s in rows),
            'Qwen4 slots busy or inconsistent with the admitted arm')


def _glimmer_slots_ready(model, rows):
    recipe = LOCAL_MODELS[model]
    if not isinstance(rows, list) or len(rows) != recipe['parallel']:
        return False
    # /props constructs default task params without the server's spec settings.
    # /slots retains actual task params only on used slots (at least the warmup).
    # --spec-type appends to b13559's initial "none" entry.
    spec = GLIMMER_SPEC[model]
    warmed = False
    for i, slot in enumerate(rows):
        if (not isinstance(slot, dict) or type(slot.get('id')) is not int or slot['id'] != i
                or type(slot.get('n_ctx')) is not int or slot['n_ctx'] != recipe['context']
                or slot.get('is_processing') is not False or slot.get('speculative') is not True):
            return False
        if 'params' in slot:
            params = slot['params']
            if not isinstance(params, dict) or params.get('speculative.types') not in (spec, 'none,' + spec):
                return False
            warmed = True
    return warmed


def verify(rt, model, invocation, key):
    status, _ = response(rt, invocation, '/v1/models', None)
    require(status == 401, 'local metadata accepted without the picker credential')
    model_identity(rt,model,invocation,key)
    if model in QWEN4_MODELS:
        check_qwen4_slots(rt, model, invocation, key)
    elif model in QWEN4_STRATA_MODELS:
        want_slots = int(LOCAL_MODELS[model].get('parallel', 1))
        ctx = LOCAL_MODELS[model]['context']
        rows = api(rt, invocation, '/slots', key)
        require(isinstance(rows, list) and len(rows) == want_slots
                and {r['id'] for r in rows} == set(range(want_slots))
                and all(r['n_ctx'] == ctx and r['is_processing'] is False for r in rows),
                f'{model} did not admit {want_slots} idle {ctx}-token slots')
    payload = dict(model=model, messages=[dict(role='user', content='What is 6 times 7? Reply only with the integer.')],
                   temperature=0)
    if model in GLIMMER_MODELS:
        # Glimmer still reasons with "none" and can exhaust 64 tokens before
        # emitting any answer. Use the same effort as the qualified OMP client.
        payload.update(reasoning_effort='low', max_tokens=256)
    else:
        payload.update(max_tokens=64, chat_template_kwargs={'enable_thinking': False})
        if model == 'hy4-flash':
            payload['reasoning_effort'] = 'none'
    v=api(rt,invocation,'/v1/chat/completions',key,payload,timeout=120); c=v['choices'][0]
    require(v.get('model')==model and c['finish_reason']=='stop' and c['message']['content'].strip()=='42','incorrect local warm answer or identity')
    if model in GLIMMER_MODELS:
        require(_glimmer_slots_ready(model, api(rt, invocation, '/slots', key)),
                'Glimmer slots busy, wrong size or incorrect proposal mode')


def idle(rt,model,invocation,key):
    model_identity(rt,model,invocation,key)
    if model in GLIMMER_MODELS:
        clean = _glimmer_slots_ready(model, api(rt, invocation, '/slots', key))
    elif model in QWEN4_MODELS:
        check_qwen4_slots(rt, model, invocation, key)
        clean = True
    elif model.startswith('qwen36-exl3-'):
        rows = api(rt, invocation, '/get_load', key)
        clean = len(rows) == 1 and rows[0]['dp_rank'] == 0 and rows[0]['num_reqs'] == rows[0]['num_waiting_reqs'] == 0
    else:
        rows = api(rt, invocation, '/slots', key)
        want_slots = int(LOCAL_MODELS[model].get('parallel', 1))
        clean = (isinstance(rows, list) and len(rows) == want_slots
                 and {r['id'] for r in rows} == set(range(want_slots))
                 and all(r['is_processing'] is False and r['n_ctx'] == LOCAL_MODELS[model]['context'] for r in rows))
        if model == 'hy4-flash':
            # Maya has a detached Responses queue in addition to active slots.
            status = api(rt, invocation, '/v1/status', key)
            clean = clean and status['model'] == model and status['activity']['in_flight'] == 0
            jobs = status['responses']['jobs']
            clean = clean and jobs['running'] == jobs['queued'] == 0
    # Native's allowlist only accepts synchronous chat: even a queued handler
    # whose client disconnected owns its TCP socket until it returns (CLOSE-WAIT).
    clients = rt.command(['ss','-Hnt','state','connected','exclude','time-wait','sport = :8080'],timeout=3)
    require(clean and not clients.stderr.strip() and not clients.stdout.strip(), 'local inference client active')


def await_health(rt, tx, model, inv, key, deadline):
    while time.monotonic() < deadline:
        checked_tx(rt, tx, model)
        if listener(rt, inv):
            try:
                status, data = response(rt, inv, '/health', key, timeout=3)
            except (OSError, http.client.HTTPException):
                # Only an idempotent health probe; never replay an inference.
                pass
            else:
                require(status in (200, 503), f'local health returned HTTP {status}')
                if status == 200:
                    if model not in ('hy4-flash', *STRATA_LOCAL_MODELS):
                        return  # SGLang returns an empty body; llama.cpp returns its own JSON.
                    health = json.loads(data)
                    require(health['model'] == model and health['api_key'] is True,
                            'incorrect local health identity or missing auth')
                    loaded = health['unloaded'] is False if model == 'hy4-flash' else health['loaded'] is True
                    if loaded and health['status'] == 'ok':
                        require(health['max_context'] == LOCAL_MODELS[model]['context'], 'incorrect local health context')
                        return
        time.sleep(.5)
    raise RuntimeError('local backend startup exceeded deadline')


def remove_work(inv):
    work = work_dir(inv)
    if work.exists():
        require(not work.is_symlink() and work.is_dir(), 'unsafe local scratch generation')
        shutil.rmtree(work)


@contextmanager
def startup_deadline(deadline):
    # HTTPConnection's timeout covers a single socket operation, not the
    # complete load and warm answer. The timer is disarmed before restoration.
    def expired(*_):
        raise RuntimeError('local worker startup and warmup deadline exceeded')

    remaining = deadline - time.monotonic()
    require(remaining > 0, 'local launch deadline expired')
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def worker_logs(work, key):
    # SGLang prints the resolved config (including the bearer) on startup.
    # Interpose before executing any engine, including native child processes.
    secret = key.encode('ascii')
    require(secret and b'\n' not in secret and b'\r' not in secret, 'invalid bearer')
    out = (work/'worker.log').open('xb', buffering=0)
    reader, writer = os.pipe()
    if os.fork() == 0:
        os.close(writer)
        try:
            with os.fdopen(reader, 'rb') as stream:
                for line in stream:
                    line = line.replace(secret, b'[REDACTED]')
                    out.write(line)
                    sys.stderr.buffer.write(line)
                    sys.stderr.buffer.flush()
        finally:
            os._exit(0)
    out.close()
    os.close(reader)
    os.dup2(writer, 1)
    os.dup2(writer, 2)
    os.close(writer)


def startup_logs(rt, model, invocation):
    work = work_dir(invocation)
    logs = [work/'worker.log']
    if model == 'hy4-flash':
        logs.append(work/'maya/engine.log')
    elif model in STRATA_LOCAL_MODELS:
        logs.append(work/'engine.log')
    sizes = {}
    for path in logs:
        require(path.resolve(strict=True) == path and path.is_file(), 'missing local startup log')
        with path.open(errors='replace') as log:
            for line in log:
                require(not (rt.FATAL.search(line) or rt.PRODUCTION_RECOVERY.search(line)),
                        'local worker logged a fatal allocation or recovery')
        sizes[str(path.relative_to(work))] = path.stat().st_size
    return sizes


def start(rt, model, key):
    tx = transaction_path(rt)
    beat = checked_tx(rt, tx, model)
    root = rt.picker_authority(model)
    require(rt.state(root)['mode'] == 'committed', 'picker not disarmed')
    permit = tx/'local-admission.json'
    binding = {k:beat[k] for k in PERMIT_FIELDS}
    require(rt.load(permit) == binding, 'missing settled local admission')
    arm = os.environ.get('QWEN4_TRIAL_ARM') if model in QWEN4_MODELS else None
    if arm is not None:
        adapter(model).qwen4_recipe(arm, model)
        binding['qwen4_trial_arm'] = arm
    strata_arm = os.environ.get('QWEN4_STRATA_ARM') if model in QWEN4_STRATA_MODELS else None
    if strata_arm is not None:
        adapter(model).qwen4_strata_recipe(strata_arm, model)
        binding['qwen4_strata_arm'] = strata_arm
    permit.unlink()
    require(rt.unit_info(UNIT)['LoadState'] == 'not-found', 'local unit is not released')
    rt.save(tx/'local-worker-permit.json', binding)
    # Apply EXL3's qualified memory/FD limits without relaxing the picker's task cap.
    exl = model.startswith('qwen36-exl3-')
    properties = ['Restart=no', 'KillMode=control-group', 'TimeoutStopSec=25',
                  'MemoryMax=48G' if exl else 'MemoryMax=53G', 'MemorySwapMax=0', 'OOMPolicy=stop',
                  'TasksMax=512', 'LimitCORE=0', 'UMask=0077']
    properties.append(f'ExecStopPost={sys.executable} -B {Path(__file__).resolve()} driver-release')
    if exl:
        properties.append('LimitNOFILE=65536')
    started = time.monotonic()
    archive = root/'retained-switches'/tx.name
    phase = 'launch_unit'
    inv = None
    try:
        subprocess.run(['systemd-run', '--user', '--quiet', '--collect', '--unit='+UNIT, '--service-type=exec',
                        *(arg for prop in properties for arg in ('-p', prop)), '--setenv=PICKER_TX='+str(tx),
                        '--setenv=INFER_DATA_DIR='+str(BASE.parent),
                        *(['--setenv=QWEN4_TRIAL_ARM='+arm] if arm is not None else []),
                        *(['--setenv=QWEN4_STRATA_ARM='+strata_arm] if strata_arm is not None else []),
                        sys.executable, '-B', str(Path(__file__).resolve()), 'worker', model], check=True)
        phase = 'bind_generation'
        inv = unit_id(rt)
        launch = dict(model_id=model, boot_id=rt.boot_id(), invocation=inv)
        require(rt.selected_local_state(tx)['STRATA_PRESET'] == model and int(rt.unit_info(UNIT)['ExecMainStartTimestampMonotonic'])
                >= int(started * 1_000_000) and unit_id(rt) == inv, 'local launch generation changed')
        rt.save(archive/'local-launched.json', launch)
        rt.save(tx/'local-launched.json', launch)
        deadline = started + 420
        with startup_deadline(deadline):
            phase = 'backend_health'
            await_health(rt, tx, model, inv, key, deadline)
            phase = 'authenticated_warmup'
            verify(rt, model, inv, key)
            phase = 'startup_log_gate'
            logs = startup_logs(rt, model, inv)
            phase = 'ready_receipt'
            checked_tx(rt, tx, model)
            require(unit_id(rt) == inv, 'warm generation changed')
            rt.save(tx/'local-ready.json', dict(launch, passed=True, answer='42', finish_reason='stop',
                                                startup_log_bytes=logs, start=started, end=time.monotonic()))
    except BaseException as exc:
        # Preserve the first failure, without command arguments, request bodies
        # or exception text. Losing diagnostics must not bypass cleanup.
        try:
            rt.save(archive/'local-worker-failure.json', rt.guard_diagnostic(exc, phase))
        except Exception:
            exc.add_note('Could not persist sanitized local worker failure')
        if inv is not None:
            try:
                if rt.unit_info(UNIT).get('InvocationID') == inv:
                    rt.systemctl('stop', UNIT)
                if rt.unit_info(UNIT).get('InvocationID') != inv:
                    remove_work(inv)
            except Exception:
                exc.add_note('Local worker cleanup incomplete')
        raise


def main():
    os.umask(0o077);p=argparse.ArgumentParser();p.add_argument('command',choices=('preflight','start','worker','verify','idle','stop','driver-release'));p.add_argument('model',choices=LOCAL_MODELS,nargs='?');a=p.parse_args();model=a.model;require(bool(model)==(a.command not in ('stop','driver-release')),'model argument mismatch')
    if a.command=='preflight':preflight(model);return
    rt=runtime()
    if a.command == 'driver-release':
        # Keep the transient unit and its cgroup attributable until NVML and the
        # listening socket table have both released the worker across one monitor interval.
        inv=os.environ.get('INVOCATION_ID');require(inv and rt.unit_info(UNIT).get('InvocationID')==inv,'wrong driver-release generation')
        deadline=time.monotonic()+12;quiet=None
        while time.monotonic()<deadline:
            sockets,gpu=rt.handoff.inventory(rt);now=time.monotonic()
            if sockets or gpu:quiet=None
            elif quiet is None:quiet=now
            elif now-quiet>=1:return
            time.sleep(.2)
        raise RuntimeError('driver or listener did not release local service')
    if a.command=='stop':
        tx = transaction_path(rt)
        checked_tx(rt, tx)
        inv = unit_id(rt)
        require(rt.load(tx/'outgoing-worker-groups.json')['invocations'].get(UNIT) == inv,
                'refusing to stop different local generation')
        rt.systemctl('stop', UNIT)
        remove_work(inv)
        return
    key=rt.load(rt.SGLANG_CONFIG)['api_key']
    if a.command=='start':start(rt,model,key);return
    inv=unit_id(rt)
    if a.command=='worker':
        require(inv == os.environ.get('INVOCATION_ID') and rt.unit_info(UNIT).get('MainPID') == str(os.getpid()),
                'not managed local worker')
        tx = transaction_path(rt)
        permit = tx/'local-worker-permit.json'
        saved = rt.load(permit)
        beat = checked_tx(rt, tx, model, owner=saved['owner'])
        # A manager-global environment variable cannot authorize a candidate.
        if model in QWEN4_MODELS:
            if 'qwen4_trial_arm' in saved:
                arm = saved.pop('qwen4_trial_arm')
                require(os.environ.get('QWEN4_TRIAL_ARM') == arm, 'Qwen4 worker arm differs from permit')
                adapter(model).qwen4_recipe(arm, model)
            else:
                os.environ.pop('QWEN4_TRIAL_ARM', None)
        if model in QWEN4_STRATA_MODELS:
            if 'qwen4_strata_arm' in saved:
                sarm = saved.pop('qwen4_strata_arm')
                require(os.environ.get('QWEN4_STRATA_ARM') == sarm, 'Qwen4 Strata worker arm differs from permit')
                adapter(model).qwen4_strata_recipe(sarm, model)
            else:
                os.environ.pop('QWEN4_STRATA_ARM', None)
        require(saved == {k:beat[k] for k in PERMIT_FIELDS}, 'worker not admitted')
        permit.unlink()
        w = work_dir(inv)
        w.mkdir(mode=0o700)
        if model in QWEN4_MODELS:
            (w/'qwen4-arm').write_text(adapter(model).qwen4_selected_arm(model), encoding='ascii')
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        worker_logs(w, key)
        adapter(model).launch(model, key, w)
        raise RuntimeError('launcher returned')
    if a.command=='idle':idle(rt,model,inv,key)
    else:verify(rt,model,inv,key)

if __name__=='__main__':main()
