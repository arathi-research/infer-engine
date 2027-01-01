"""One CPU-only Glimmer or matched Qwen4 arm inside a fresh memory-bounded systemd unit."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import threading
from time import monotonic

from bridge import bridge
from context_probe import run_context
from omp_wave import run_wave
from panel import run_panel
from runtime import server


GIB = 1 << 30
PAGE_BYTES = os.sysconf('SC_PAGE_SIZE')


class Stop(RuntimeError):
    """Only fixed policy codes, never client errors or credentials."""


def _group(pid='self'):
    line = Path(f'/proc/{pid}/cgroup').read_text().strip()
    if not line.startswith('0::/') or '\n' in line or '..' in Path(line[3:]).parts or line == '0::/':
        raise Stop('expected non-root unified cgroup')
    return Path('/sys/fs/cgroup') / line[4:]


def _limits(group):
    maximum = (group / 'memory.max').read_text().strip()
    if (not maximum.isdecimal() or not 0 < int(maximum) <= 23 * GIB
            or (group / 'memory.swap.max').read_text().strip() != '0'):
        raise Stop('expected MemoryMax <= 23G and MemorySwapMax=0')
    return int(maximum)


def _fields(path, keys=None):
    with path.open() as stream:
        return {k: int(v) for k, v in map(str.split, stream) if keys is None or k in keys}


def _snapshot(group, run):
    if _group() != group:
        raise Stop('cgroup changed')
    with Path('/proc/meminfo').open() as stream:
        memory = {}
        for line in stream:
            if line.startswith(('MemFree:', 'MemAvailable:')):
                key, value, _ = line.split()
                memory[key] = int(value) * 1024
                if len(memory) == 2:
                    break
    host = ('pswpin', 'pswpout', 'oom_kill')
    vm = _fields(Path('/proc/vmstat'), host)
    stats = _fields(group / 'memory.stat', ('pswpin', 'pswpout'))
    events = _fields(group / 'memory.events')
    swap = _fields(group / 'memory.swap.events')
    if not {'max', 'oom', 'oom_kill'} <= events.keys() or not {'max', 'fail'} <= swap.keys():
        raise Stop('incomplete cgroup events')
    return dict(available=memory['MemAvailable:'], mem_free=memory['MemFree:'],
                free=shutil.disk_usage(run).free, limit=_limits(group),
                current=int((group / 'memory.current').read_text()),
                peak=int((group / 'memory.peak').read_text()),
                swap=int((group / 'memory.swap.current').read_text()),
                events=events | {'swap_' + k: v for k, v in swap.items()}
                | {k: stats[k] for k in ('pswpin', 'pswpout')},
                host={k: vm[k] for k in host})


def _record(r, row, *, functional_only=False, segment='before_ready'):
    r['samples'] = r.get('samples', 0) + 1
    r['memory_limit_bytes'] = row['limit']
    for key, field in (('available', 'min_mem_available_bytes'), ('mem_free', 'min_mem_free_bytes'),
                       ('free', 'min_disk_free_bytes')):
        r[field] = min(r.get(field, row[key]), row[key])
    for key in ('current', 'peak', 'swap'):
        field = 'max_cgroup_' + key + '_bytes'
        r[field] = max(r.get(field, 0), row[key])
    r['worker_events'] = row['events']
    host = row['host']
    base = r.setdefault('host_start', host)
    delta = {k: v - base[k] for k, v in host.items()}
    if functional_only:
        previous = r.get('host_delta', {})
        totals = r.setdefault('host_segments', {}).setdefault(segment, {})
        for key, value in delta.items():
            totals[key] = totals.get(key, 0) + value - previous.get(key, 0)
        r['page_size_bytes'] = PAGE_BYTES
        r['host_paging_bytes'] = (delta['pswpin'] + delta['pswpout']) * PAGE_BYTES
    r['host_delta'] = delta
    if row['swap'] or any(row['events'].values()):
        raise Stop('worker swap or memory event')
    if row['current'] >= row['limit']:
        raise Stop('cgroup memory exhausted')
    if row['available'] < 8 * GIB or row['free'] < 16 * GIB:
        raise Stop('host or disk headroom')
    if functional_only:
        if delta['oom_kill'] or any(host[k] < 0 or delta[k] < previous.get(k, 0) for k in host):
            raise Stop('host OOM or counter reset')
        if r['host_paging_bytes'] > 8 << 20:
            raise Stop('functional host paging limit exceeded')
    elif delta['pswpout'] or delta['oom_kill'] or delta['pswpin'] < 0:
        raise Stop('host swap-out, OOM or counter reset')


def _resident(resources, status, period):
    # File-backed pages may still be charged to another cgroup.
    values = {}
    for line in status:
        if line.startswith(('VmRSS:', 'VmHWM:')):
            name, count, unit = line.split()
            if unit != 'kB' or int(count) <= 0:
                raise Stop('invalid server resident memory')
            values[name] = int(count) * 1024
    if len(values) != 2:  # /proc still exists for an unreaped zombie.
        raise Stop('missing server resident memory')
    # VmHWM is cumulative since exec; VmRSS peaks distinguish the two periods.
    for bucket in (resources, resources.setdefault(period, {})):
        for key, value in values.items():
            field = 'max_server_' + key[:-1].lower() + '_bytes'
            bucket[field] = max(bucket.get(field, 0), value)
        bucket['server_samples'] = bucket.get('server_samples', 0) + 1


def _server_memory(resources, pid, period):
    try:
        with Path(f'/proc/{pid}/status').open() as status:
            _resident(resources, status, period)
    except (FileNotFoundError, ProcessLookupError):
        raise Stop('server exited') from None


def _children():
    return Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()


def _loading_child(exe):
    for pid in _children():
        try:
            if Path(f'/proc/{pid}/exe').samefile(exe):
                return int(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return None


def _interrupt(exe, server_pid):
    # Startup is blocking and post.pid is not yet available. Pin the direct
    # child before checking ownership and executable again to avoid PID reuse.
    for pid in _children():
        try:
            fd = os.pidfd_open(int(pid))
            try:
                if pid not in _children():
                    continue
                if int(pid) == server_pid or (server_pid is None and Path(f'/proc/{pid}/exe').samefile(exe)):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                    return
            finally:
                os.close(fd)
        except (ProcessLookupError, FileNotFoundError):
            pass  # Reaped concurrently by the owning context manager.


def _probe(args, post, deadline, receipt):
    if args.probe == 'panel':
        return run_panel(post, clients=args.slots, rounds=args.rounds, seed=args.seed)
    if args.probe == 'context':
        return run_context(post, window=args.window, seed=args.seed)
    receipt['_phase'] = 'omp_bridge'
    work = args.run / 'omp'
    work.mkdir(mode=0o700)
    with bridge(post.sock, target=args.target) as (url, key):
        receipt['_phase'] = 'omp_wave'
        result = run_wave(url, args.target, key, work, clients=args.slots, timeout=deadline - monotonic())
        if key in json.dumps(result, allow_nan=False):
            raise Stop('credential in wave output')
        receipt['_phase'] = 'omp_shutdown'
        return result


def _reason(error):
    if isinstance(error, Stop):
        return str(error)
    name = type(error).__name__
    frame = error.__traceback__
    if frame is None:
        return name
    while frame.tb_next:
        frame = frame.tb_next
    return f'{name} at {frame.tb_frame.f_code.co_name}:{frame.tb_lineno}'


def _fail(receipt, reason, phase=None):
    if 'failure' not in receipt:
        receipt.update(failure=reason, failure_phase=phase or receipt.get('_phase', 'admission'))


def _trial(args, receipt, deadline):
    group = _group()
    work = args.run / 'server'
    work.mkdir(mode=0o700)
    done = threading.Event()
    sampling = threading.RLock()
    server_pid = None

    resources = receipt['resources']
    segment = 'before_ready'

    def sample():
        # Serialize the read as well as accounting at the two phase boundaries.
        with sampling:
            row = _snapshot(group, args.run)
            phase = receipt['_phase']
            period = 'before_ready' if phase in ('admission', 'server_start') else 'after_ready'
            bucket = resources.setdefault(period, {})
            bucket['min_mem_free_bytes'] = min(bucket.get('min_mem_free_bytes', row['mem_free']), row['mem_free'])
            _record(resources, row, functional_only=args.functional_only, segment=segment)
            if resources['host_delta']['pswpin']:
                resources.setdefault('swap_in_phase', phase)
            pid = _loading_child(args.exe) if phase == 'server_start' else server_pid
            if pid is not None:
                _server_memory(resources, pid, period)
        if monotonic() >= deadline:
            raise Stop('timeout')

    def watch():
        while not done.wait(0.25):
            try:
                sample()
            except Exception as error:
                _fail(receipt, _reason(error))
            if 'failure' in receipt:
                _interrupt(args.exe, server_pid)

    sample()  # Admission and host paging baseline before even launching the server.
    if 'failure' in receipt:
        return
    receipt['_phase'] = 'server_start'
    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        with server(args.exe, args.weights, work, slots=args.slots, window=args.window,
                    mode=args.mode, threads=args.threads, batch_threads=args.batch_threads,
                    draft_max=args.draft_max, kv=args.kv, target=args.target,
                    loading=args.loading, cache_prompt=args.omp_cache, ubatch=args.ubatch,
                    request_timeout=args.timeout) as post:
            if _group(post.pid) != group:
                raise Stop('server outside trial cgroup')
            # Bracket even very short probes. Never race a status read against
            # teardown, which reaps the child and permits PID reuse.
            with sampling:
                if args.functional_only:
                    sample()
                    segment = 'request'
                _server_memory(resources, post.pid, 'after_ready')
                server_pid = post.pid
                receipt['_phase'] = args.probe
            try:
                if 'failure' not in receipt:
                    receipt['measurements'] = _probe(args, post, deadline, receipt)
            finally:
                with sampling:
                    server_pid = None
                    if args.functional_only:
                        try:
                            sample()
                        finally:
                            segment = 'shutdown'
                    if receipt['measurements'] is not None:
                        _server_memory(resources, post.pid, 'after_ready')
            receipt['_phase'] = 'server_shutdown'
    finally:
        if not watcher.is_alive():
            _fail(receipt, 'monitor exited')
        done.set()
        watcher.join()
        sample()  # Includes teardown and sub-interval trials.


def _measured(receipt):
    def elapsed(value):
        return type(value) in (float, int) and value > 0

    result = receipt.get('measurements')
    if not isinstance(result, dict) or not result:
        return False
    try:
        json.dumps(result, allow_nan=False)
        if receipt['probe'] == 'context':
            return (result['window'] == receipt['window'] and result['seed'] == receipt['seed']
                    and type(result['solved']) is bool
                    and all(elapsed(result[turn]['wall_s']) for turn in ('retrieval', 'follow_up')))
        if result['clients'] != receipt['slots'] or not elapsed(result['wall_s']):
            return False
        if receipt['probe'] == 'panel':
            rows = result['tasks']
            return (result['rounds'] == receipt['rounds'] and result['seed'] == receipt['seed']
                    and isinstance(rows, list) and len(rows) == receipt['rounds'] * receipt['slots']
                    and all(elapsed(row['wall_s']) for row in rows))
        return (receipt['probe'] == 'omp' and type(result['ok']) is bool
                and elapsed(result['worker_wall_s']) and isinstance(result['workers'], list)
                and len(result['workers']) == 4 and all(type(row['ok']) is bool for row in result['workers'])
                and result['verified_task_wall_s'] == (result['wall_s'] if result['ok'] else None))
    except (KeyError, TypeError, ValueError):
        return False


def _finish(receipt):
    # A host read need not interrupt the quality probe, but disqualifies its timing.
    functional = receipt.get('functional_only', False)
    if not functional and receipt['resources'].get('host_delta', {}).get('pswpin'):
        _fail(receipt, 'host swap-in', receipt['resources'].get('swap_in_phase'))
    if not _measured(receipt):
        _fail(receipt, 'missing or malformed measurements', 'measurement_validation')
        receipt['measurements'] = None
    receipt.pop('_phase', None)
    receipt['timing_valid'] = not functional and 'failure' not in receipt
    return int('failure' in receipt)


def _directory(root, run):
    if (not root.is_absolute() or root.resolve(strict=True) != root or root not in run.parents
            or run.parent.resolve(strict=True) != run.parent):
        raise ValueError('expected canonical run path under INFER_DATA_DIR')
    run.mkdir(mode=0o700)


def _positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return value


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--target', choices=('glimmer', 'qwen4-iq4-xs'), default='glimmer')
    parser.add_argument('--loading', choices=('auto', 'mmap', 'dio'), default='auto')
    parser.add_argument('--functional-only', action='store_true',
                        help='quality only, never timing eligible; allow up to 8 MiB total host paging')
    for name in ('exe', 'weights', 'run'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--mode', choices=('plain', 'ngram', 'dflash'), required=True)
    parser.add_argument('--probe', choices=('panel', 'context', 'omp'), default='panel')
    parser.add_argument('--omp-cache', action='store_true',
                        help='reuse matching slot prefixes inside this OMP wave only')
    parser.add_argument('--window', type=int, choices=(4096, 32768, 131072, 262144), default=32768)
    parser.add_argument('--slots', type=int, choices=(1, 2, 4), default=2)
    parser.add_argument('--threads', type=_positive, default=8)
    parser.add_argument('--batch-threads', type=_positive, default=16)
    parser.add_argument('--ubatch', type=int, choices=(128, 512), default=512,
                        help='physical batch limit for both the target and trained draft')
    parser.add_argument('--draft-max', type=_positive, default=16)
    parser.add_argument('--rounds', type=_positive, default=2)
    parser.add_argument('--seed', type=int, default=173)
    parser.add_argument('--kv', default='q8_0')
    parser.add_argument('--timeout', type=_positive, default=600, help='total arm seconds including startup')
    args = parser.parse_args(argv)
    if args.omp_cache and args.probe != 'omp':
        parser.error('--omp-cache requires --probe omp')
    if args.target == 'qwen4-iq4-xs' and (args.mode == 'dflash' or args.probe == 'context'):
        parser.error('DFlash and the context template require --target glimmer')
    if args.target == 'qwen4-iq4-xs' and args.loading == 'dio':
        parser.error('direct I/O requires --target glimmer')
    return args


def main():
    args = _arguments()
    os.umask(0o077)
    _directory(Path(os.environ['INFER_DATA_DIR']), args.run)
    receipt = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    receipt.update(resources={}, measurements=None, _phase='admission')
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: _fail(receipt, 'interrupted'))
    start = monotonic()
    try:
        _trial(args, receipt, start + args.timeout)
    except Exception as error:
        _fail(receipt, _reason(error))
    receipt['elapsed_s'] = monotonic() - start
    exit_code = _finish(receipt)
    with (args.run / 'receipt.json').open('x') as out:
        json.dump(receipt, out, allow_nan=False, indent=2)
        out.write('\n')
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
