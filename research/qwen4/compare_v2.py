#!/usr/bin/env python3
"""Bracket a Qwen4 tuning arm by two controls under the campaign lease.

Examples (only after sealing v2 and explicitly selecting a v2 worker):
  compare_v2.py e4-t13-u256 e4-t13-u256-b1024
  compare_v2.py --model qwen4-35b-a3b-256k e6-t13-u256 e6-t13-u512
  compare_v2.py --np 2 e6-t13-u256 e6-t13-u512

Arms in receipts denote the launch argv. Redundant -b512, -kvq8 and the model's
default -c cannot be distinguished from omission. Explicit -pl50, -tb, -dm0
and -dp00 remain distinguishable and are restored. --np 2 supplies -c262144
and -np2 if omitted. The 256k alias promises one 256k slot, not two 128k
slots. The panel is serial even on a two-slot worker; it is not a throughput
or long-context qualification for concurrent requests.
"""
import argparse
from contextlib import closing
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import http.client
import importlib
import json
import os
from pathlib import Path
from gpu_data_root import require_shared_data_root
import signal
import statistics
import subprocess
import sys
import time
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
OPT = HERE.parent
APP = Path.home() / 'app/infer-server'
CAMPAIGN = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'inference-skill-20261117/.next128-gpu-campaign.lock')
UNIT = 'picker-local.service'
BASE_MODEL = 'qwen4-35b-a3b'
MODELS = (BASE_MODEL, BASE_MODEL + '-256k')
sys.path[:0] = [str(HERE / 'scripts'), str(OPT)]
from coord import set_gpu_state
from picker_local_native import qwen4_args, qwen4_recipe, _QWEN4_LLAMA
from picker_library import QWEN4_GGUF


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Selection(NamedTuple):
    model: str
    arm: str


_SWITCHES = {'--offline', '--no-webui', '--slots', '--jinja', '--no-repack',
             '--no-mmproj', '--spec-draft-cpu-moe'}


def _options(tokens):
    """Only the b12977 options emitted by the sealed launcher are representable."""
    args = iter(map(os.fspath, tokens))
    opts = {}
    for key in args:
        if key == '--spec-draft-n-cpu-moe':
            key = '--spec-draft-ncmoe'
        require(key.startswith('-') and key not in opts, 'unexpected or repeated worker option')
        value = None if key in _SWITCHES else next(args, None)
        require(key in _SWITCHES or (value is not None and not value.startswith('-')),
                'worker option missing its value')
        opts[key] = value
    return opts


def _effective(opts):
    opts = opts.copy()
    if opts.get('--spec-type') == 'draft-mtp':
        require(not ('--spec-draft-ncmoe' in opts and '--spec-draft-cpu-moe' in opts),
                'conflicting draft expert placement')
        if '--spec-draft-p-min' in opts:
            try:
                p = Decimal(opts['--spec-draft-p-min'])
            except InvalidOperation as exc:
                raise ValueError('invalid draft probability') from exc
            require(p in (0, Decimal('.25'), Decimal('.50'), Decimal('.75')), 'unexpected draft probability')
            opts['--spec-draft-p-min'] = f'{p:.2f}'
    return opts


def _arm(opts, model_id):
    require(model_id in MODELS, 'not a supported Qwen4 alias')
    try:
        parts = ['e' + opts['-ncmoe'], 't' + opts['-t'], 'u' + opts['-ub']]
        if opts['-b'] != '512':
            parts.append('b' + opts['-b'])
        if '-tb' in opts:
            parts.append('tb' + opts['-tb'])
        if '-C' in opts:
            require(opts['-C'] == '0x5555' and opts.get('--cpu-strict') == '1', 'unexpected CPU affinity')
            parts.append('p1')
        if '--poll' in opts:
            parts.append('pl' + opts['--poll'])
        if opts['--spec-type'] == 'draft-mtp':
            parts.append('d' + opts['--spec-draft-n-max'])
            if '--spec-draft-cpu-moe' in opts:
                parts.append('dmcpu')
            elif '--spec-draft-ncmoe' in opts:
                parts.append('dm' + opts['--spec-draft-ncmoe'])
            if '--spec-draft-p-min' in opts:
                parts.append('dp' + opts['--spec-draft-p-min'].split('.')[1])
        default_ctx = qwen4_recipe('e4-t13-u256', model_id).context
        if opts['-c'] != str(default_ctx):
            parts.append('c' + opts['-c'])
        kv = {('q8_0', 'q8_0'): '', ('q8_0', 'q4_0'): 'kvq8q4', ('q4_0', 'q4_0'): 'kvq4'}[opts['-ctk'], opts['-ctv']]
        if kv:
            parts.append(kv)
        if opts['-np'] == '2':
            parts.append('np2')
    except KeyError as exc:
        raise ValueError('missing or unsupported Qwen4 option') from exc
    arm = '-'.join(parts)
    qwen4_recipe(arm, model_id)
    return arm


def decode_arm(argv, model_id=BASE_MODEL):
    """Decode the full tuning argv returned by qwen4_args, failing closed on drift."""
    opts = _effective(_options(argv))
    arm = _arm(opts, model_id)
    require(opts == _effective(_options(qwen4_args(arm, model_id))), 'unrepresentable Qwen4 settings')
    return arm


def canonical_arm(arm, model_id=BASE_MODEL):
    return decode_arm(qwen4_args(arm, model_id), model_id)


def target(arm, model_id=BASE_MODEL, np=None):
    if np == 2 and not arm.endswith('-np2'):
        parts = arm.split('-')
        if not any(p.startswith('c') for p in parts):
            i = next((i for i, p in enumerate(parts) if p.startswith('kv')), len(parts))
            parts.insert(i, 'c262144')
        arm = '-'.join([*parts, 'np2'])
    recipe = qwen4_recipe(arm, model_id)
    require(np is None or recipe.slots == np, '--np conflicts with model/arm')
    return Selection(model_id, canonical_arm(arm, model_id))


def decode_command(argv):
    """Decode a complete, replayable v2 worker command (never log the raw argv)."""
    require(argv and Path(argv[0]) == _QWEN4_LLAMA / 'llama-server', 'not the pinned b12977 server')
    opts = _effective(_options(argv[1:]))
    model = opts.get('-a')
    arm = _arm(opts, model)
    require(opts.get('--api-key-file') and Path(opts['--api-key-file']).is_absolute(), 'not a private key-file launch')
    fixed = {'-m': str(Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / QWEN4_GGUF), '-a': model,
             '--api-key-file': opts['--api-key-file'], '--host': '127.0.0.1', '--port': '8080',
             '--offline': None, '--no-webui': None, '--slots': None, '--jinja': None,
             '--fit': 'off', '-ngl': 'all', '-fa': 'on'}
    require(opts == fixed | _effective(_options(qwen4_args(arm, model))),
            'worker cannot be reproduced by the sealed v2 launcher; explicitly select a v2 worker first')
    return Selection(model, arm)


def unit_property(key):
    return subprocess.check_output(['systemctl', '--user', 'show', UNIT, '-p', key, '--value'],
                                   text=True, timeout=5).strip()


def live():
    pid = unit_property('MainPID')
    require(pid.isdecimal() and int(pid) > 1, 'no local worker PID')
    cmd = Path('/proc', pid, 'cmdline').read_bytes().split(b'\0')
    require(cmd[-1] == b'' and unit_property('MainPID') == pid, 'worker changed during inspection')
    return decode_command([os.fsdecode(arg) for arg in cmd[:-1]])


def panel_for(selection):
    # The unmodified panel uses module globals for request/response model IDs.
    import panel
    panel.MODEL = selection.model
    panel.SCRIPTS = str(APP / 'scripts')
    return panel


def check_layout(client, selection):
    recipe = qwen4_recipe(selection.arm, selection.model)
    n = recipe.slots
    ctx = recipe.context // n
    props = client.native('/props')
    require(props['model_alias'] == selection.model and props['total_slots'] == n
            and props['default_generation_settings']['n_ctx'] == ctx and props['is_sleeping'] is False,
            'wrong worker alias, slot count or per-slot context')
    slots = client.native('/slots')
    require(len(slots) == n and {s['id'] for s in slots} == set(range(n)) and
            all(s['n_ctx'] == ctx and s['is_processing'] is False for s in slots), 'slots not idle at expected context')


def no_clients():
    sockets = subprocess.check_output(['ss', '-Hnt', 'state', 'connected', 'exclude', 'time-wait',
                                       '( sport = :8090 or sport = :8080 )'], timeout=5)
    require(not sockets.strip(), 'foreign picker/native connection; refusing to switch')


def idle(selection):
    require(live() == selection, 'unexpected active worker')
    client = panel_for(selection).Client()
    with closing(http.client.HTTPConnection('127.0.0.1', 8090, timeout=4)) as conn:
        with client.send(conn, '/status', None) as response:
            status = json.load(response)
    require(status['preset'] == selection.model and not status['busy'] and not status['switch_error'],
            'picker selection busy, failed or mismatched')
    check_layout(client, selection)
    client.unchanged()
    no_clients()


def select(selection, directory):
    stamp = str(time.monotonic_ns())
    env = dict(os.environ, QWEN4_TRIAL_ARM=selection.arm, PICKER_SELECTION_NS=stamp)
    with (directory / ('switch-' + stamp + '.log')).open('xb') as log:
        subprocess.run(['flock', '-xn', '--close', APP / '.engine-state.switch.lock', APP / 'scripts/switch-engine.sh',
                        '--switch-lease', 'local', selection.model], env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=560)
    idle(selection)


def restore(original, attempted, directory):
    status = unit_property('ActiveState')
    require(status in ('active', 'inactive', 'failed'), 'transitional worker not safe to replace: ' + status)
    sys.path.insert(0, str(APP / 'scripts'))
    saved = importlib.import_module('context-router').persisted_selection()
    require(saved.get('ENGINE') == 'local' and saved.get('STRATA_PRESET') in
            {s.model for s in [original, *attempted]}, 'unrelated selection; restoration refused')
    if status == 'active' and saved.get('LOCAL_INVOCATION'):
        current = live()
        require(current in attempted or current == original, 'unrelated worker; restoration refused')
        idle(current)
        if current == original:
            return
    else:
        # A failed startup has no committed selection to probe. Never bypass
        # admission on an arbitrary active worker: the sealed switch rechecks
        # the retained local-launched.json, InvocationID, boot and cgroup.
        require(status != 'active' or saved['STRATA_PRESET'] in {s.model for s in attempted},
                'unrecognized uncommitted launch; restoration refused')
        no_clients()
        listeners = subprocess.check_output(['ss', '-Hlnt', 'sport = :8080'], timeout=5).strip()
        if listeners:
            require(status == 'active' and live() in attempted, 'unattributed native listener; restoration refused')
    select(original, directory)


def _check_foreign_8090(pid, seen_own):
    def snap():
        rows = [r.split() for r in subprocess.check_output(
            ['ss', '-Hntp', 'state', 'established', '( sport = :8090 or dport = :8090 )'], text=True, timeout=5).splitlines()]
        now = time.monotonic()
        foreign = set()
        unattributed = set()
        for cols in rows:
            if cols[3].endswith(':8090'):
                owners = ' '.join(cols[4:])
                if f'pid={pid},' in owners:
                    seen_own[cols[2]] = now
                elif 'pid=' in owners:
                    foreign.add(cols[2])
                else:
                    unattributed.add(cols[2])
        for peer in [k for k, t in seen_own.items() if now - t > 5.0]:
            del seen_own[peer]
        # A known foreign PID supersedes even a recently recycled own endpoint.
        require(not foreign, 'foreign picker client: ' + ', '.join(sorted(foreign)))
        suspects = [r[3] for r in rows if r[2].endswith(':8090') and r[3] not in seen_own]
        # A client row without our PID is not evidence that an unknown peer
        # belongs to us. Only an unpaired loopback server row gets a retry.
        require(not unattributed.intersection(suspects), 'unattributed picker client')
        return suspects
    suspects = snap()
    if suspects:
        require(all(p.startswith(('127.0.0.1:', '[::1]:')) for p in suspects), 'non-loopback picker client')
        # ss can miss the client half while connecting/closing; re-ingest own sockets on the retry.
        time.sleep(.05)
        still = snap()
        require(not still, 'foreign picker client: ' + ', '.join(still))


def sample(group):
    info = dict(v.split(':', 1) for v in Path('/proc/meminfo').read_text().splitlines())
    vm = dict(v.split() for v in Path('/proc/vmstat').read_text().splitlines())
    st = dict(v.split() for v in (group / 'memory.stat').read_text().splitlines())
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free,utilization.gpu,power.draw',
                                   '--format=csv,noheader,nounits'], text=True, timeout=2).strip().split(',')
    return dict(t=time.time(), gpu_free_mib=int(gpu[0]), gpu_util_pct=int(gpu[1]), gpu_w=float(gpu[2]),
                mem_available_gib=int(info['MemAvailable'].split()[0]) / 1048576, anon_gib=int(st['anon']) / 2**30,
                file_gib=int(st['file']) / 2**30, swap_bytes=int((group / 'memory.swap.current').read_text()),
                paging=[int(vm[k]) for k in ('pswpin', 'pswpout', 'oom_kill')])


def guarded(cmd, directory, label, limit):
    cgroup = unit_property('ControlGroup')
    require(cgroup.startswith('/') and cgroup.endswith('/' + UNIT), 'wrong picker cgroup')
    group = Path('/sys/fs/cgroup') / cgroup.lstrip('/')
    initial = sample(group)
    seen_own = {}
    count = 0
    gpu_min = initial['gpu_free_mib']
    host_min = initial['mem_available_gib']
    require(gpu_min >= 1536 and host_min >= 8 and initial['swap_bytes'] == 0, 'panel admission memory floor')
    end = time.monotonic() + limit
    with (directory / (label + '.log')).open('xb') as log, (directory / (label + '-resources.jsonl')).open('x') as out:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, TMPDIR=str(HERE / 'tmp'), PYTHONDONTWRITEBYTECODE='1'))
        try:
            while True:
                x = sample(group)
                print(json.dumps(x), file=out, flush=True)
                count += 1
                gpu_min = min(gpu_min, x['gpu_free_mib'])
                host_min = min(host_min, x['mem_available_gib'])
                require(host_min >= 8 and gpu_min >= 1536 and x['swap_bytes'] == 0 and x['paging'] == initial['paging'],
                        'memory or paging guard')
                _check_foreign_8090(proc.pid, seen_own)
                if proc.poll() is not None:
                    break
                require(time.monotonic() < end, 'benchmark timeout')
                time.sleep(.45)
            if proc.returncode:
                raise RuntimeError(f'{label} exit {proc.returncode}; see {directory}')
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
    return dict(gpu_free_min_mib=gpu_min, host_available_min_gib=host_min, samples=count)


def run_panel(selection, path):
    # panel.run and Client.idle hard-code total_slots == 1. Reuse its actual
    # transport, peer pinning, fixtures, tokenization and scoring; never spoof
    # a one-slot /props or /slots response to make the original panel pass.
    p = panel_for(selection)
    client = p.Client()
    recipe = qwen4_recipe(selection.arm, selection.model)
    os.umask(0o077)
    with path.open('x'):
        pass
    report = dict(schema=2, model=selection.model, arm=selection.arm, invocation=client.gen[0],
                  panel_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),
                  harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), started_ns=time.time_ns(),
                  stage='admission', samples=[], summary={'correct': False},
                  design=dict(seed=p.SEED, max_tokens=p.CAP, temperature=0, cache_prompt=False,
                              warmup_excluded=True, scored_count=6, slots=recipe.slots,
                              per_slot_context=recipe.context // recipe.slots, concurrent_requests=1))

    def interrupted(*_):
        raise p.Invalid('panel interrupted')

    def submit(req, row):
        report['stage'] = row['id']
        p.save(path, report)
        return client.chat(req, row)

    signal.signal(signal.SIGTERM, interrupted)
    try:
        check_layout(client, selection)
        warm = report['warmup'] = {'id': 'warmup'}
        text, *tool = submit(p.request([p.message('user', 'What is 29 plus 18? Reply with the integer only.')]), warm)
        warm['correct'] = text.strip() == '47' and not any(tool) and warm['finish'] == 'stop'
        p.need(warm['correct'], 'warmup contract failed')
        samples = report['samples']
        for task in p.TASKS:
            row = {'id': task[0]}
            samples.append(row)
            p.verify_code(submit(p.request([p.message('user', p.LANG + task[2])]), row), row, task)
        row = {'id': 'read-policy'}
        samples.append(row)
        _, kind, name, raw, call_id = submit(p.request(p.TOOL_MESSAGES, tools=[p.TOOL]), row)
        try:
            pairs = json.loads(raw, object_pairs_hook=lambda v: tuple(v))
        except (ValueError, RecursionError):
            pairs = None
        row['correct'] = bool(kind == 'function' and call_id and name == 'read_file' and pairs == (('path', 'policy.txt'),)
                              and row['finish'] == 'tool_calls')
        row['semantic'] = {'name': 'read_file', 'path': 'policy.txt'} if row['correct'] else {'grant': 'refused'}
        p.need(row['correct'], 'tool call did not satisfy read-only grant')
        with p.tempfile.TemporaryDirectory() as work:
            fixture = Path(work) / 'policy.txt'
            fixture.write_text(p.POLICY)
            tool_result = fixture.read_text()
        call = {'id': 'call_policy', 'type': 'function', 'function': {'name': name, 'arguments': '{"path":"policy.txt"}'}}
        history = [*p.TOOL_MESSAGES, {'role': 'assistant', 'content': '', 'tool_calls': [call]},
                   {'role': 'tool', 'tool_call_id': call['id'], 'content': tool_result}]
        row = {'id': 'implement-policy'}
        samples.append(row)
        p.verify_code(submit(p.request(history, tools=[p.TOOL]), row), row, p.POLICY_TASK)
        probe = report['prefill_4k'] = {'id': 'prefill-4k'}
        req, probe['server_tokenizer_prompt_tokens'] = p.prefill_request(client)
        text, *tool = submit(req, probe)
        p.need(abs(probe['server_tokenizer_prompt_tokens'] - probe['usage']['prompt_tokens']) <= 1
               and abs(probe['timings']['prompt_n'] - 4096) <= 9, '4K fresh prefill count mismatch')
        probe['correct'] = text.strip() == 'ZINC-720' and not any(tool) and probe['finish'] == 'stop'
        check_layout(client, selection)
        client.unchanged()
        report['summary'].update(correct=len(samples) == 6 and all(s['correct'] for s in samples) and probe['correct'],
                                 decode_tps=statistics.median(s['timings']['predicted_per_second'] for s in samples),
                                 ttft_s=statistics.median(s['ttft_s'] for s in samples),
                                 prefill_4k_tps=probe['timings']['prompt_per_second'], prefill_4k_ttft_s=probe['ttft_s'],
                                 fingerprints=[s['output_sha256'] for s in samples],
                                 semantic_fingerprints=[p.digest(s['semantic']) for s in samples])
        report['stage'] = 'complete'
    except (Exception, KeyboardInterrupt) as exc:
        report['error'] = str(exc) if isinstance(exc, p.Invalid) else type(exc).__name__
    finally:
        report['finished_ns'] = time.time_ns()
        p.save(path, report)
    return 0 if report['summary']['correct'] and 'error' not in report else 1


def trial(directory, label, selection):
    idle(selection)
    path = directory / (label + '.json')
    set_gpu_state('scoring', active_arm=selection.arm, current_run_id=directory.name)
    try:
        mem = guarded([sys.executable, '-B', Path(__file__), '_panel', selection.model, selection.arm, path],
                      directory, label, 120)
    finally:
        set_gpu_state('switching', active_arm=selection.arm, current_run_id=directory.name)
    summary = json.loads(path.read_text())['summary']
    print(label, selection.arm, {k: summary[k] for k in ('correct', 'decode_tps', 'ttft_s', 'prefill_4k_tps', 'prefill_4k_ttft_s')},
          mem, flush=True)
    return dict(model=selection.model, arm=selection.arm, summary=summary, memory=mem)


def decision(a, b, rows):
    left, cand, right = [row['summary'] for row in rows]
    parity = all(s['correct'] for s in (left, cand, right)) and left['fingerprints'] == cand['fingerprints'] == right['fingerprints']
    metrics = {}
    for k, sign in [('decode_tps', 1), ('ttft_s', -1), ('prefill_4k_tps', 1), ('prefill_4k_ttft_s', -1)]:
        x, y, z = [s[k] ** sign for s in (left, cand, right)]
        best = max(x, z)
        metrics[k] = {'worst_gain': y / best - 1, 'secondary_ok': y >= .97 * best, 'noise': best / min(x, z) - 1}
    opts_a = _effective(_options(qwen4_args(a.arm, a.model)))
    opts_b = _effective(_options(qwen4_args(b.arm, b.model)))
    diff = {k for k in opts_a.keys() | opts_b.keys() if opts_a.get(k) != opts_b.get(k) or (k in opts_a) != (k in opts_b)}
    primary = 'prefill_4k_tps' if diff and diff <= {'-ub', '-b', '-tb'} else 'decode_tps'
    gain = metrics[primary]
    return dict(control=a.arm, candidate=b.arm, model=a.model, rows=rows, parity=parity, primary=primary, metrics=metrics,
                passed=parity and gain['worst_gain'] > max(.01, gain['noise']) and all(v['secondary_ok'] for v in metrics.values()))


def main():
    if sys.argv[1:2] == ['_panel']:
        require_shared_data_root()
        model, arm, path = sys.argv[2:]
        return run_panel(target(arm, model), Path(path))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('control')
    parser.add_argument('candidate')
    parser.add_argument('--model', choices=MODELS, default=BASE_MODEL)
    parser.add_argument('--np', choices=(1, 2), type=int, help='require this many slots on both arms')
    args = parser.parse_args()
    try:
        a, b = [target(arm, args.model, args.np) for arm in (args.control, args.candidate)]
    except ValueError as exc:
        parser.error(str(exc))
    os.umask(0o077)
    directory = HERE / f'compare-{time.time_ns()}'
    require_shared_data_root()
    with CAMPAIGN.open('rb') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = live()
        idle(original)
        directory.mkdir(mode=0o700)
        print('receipts', directory, flush=True)
        (directory / 'incoming.json').write_text(json.dumps(original._asdict(), indent=2) + '\n')
        attempted = set()
        rows = []
        current = original
        set_gpu_state('switching', active_arm=original.arm, current_run_id=directory.name)
        try:
            for label, selection in [('A1', a), ('B', b), ('A2', a)]:
                if selection != current:
                    idle(current)
                    attempted.add(selection)
                    select(selection, directory)
                    current = selection
                rows.append(trial(directory, label, selection))
        finally:
            if attempted:
                restore(original, attempted, directory)
            else:
                idle(original)
            set_gpu_state('idle', active_arm=original.arm)
        result = decision(a, b, rows)
        (directory / 'decision.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps({k: v for k, v in result.items() if k != 'rows'}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
