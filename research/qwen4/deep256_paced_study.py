"""One thermally paced replay of complete native CPU pool calls."""
import argparse
from functools import partial
import json
from ipaddress import IPv4Address
import os
from pathlib import Path
import selectors
import subprocess
import time

import deep256_campaign_avx as avx
import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_panel import need
import deep256_pool_study as pool
import deep256_single_study as single

ISSUE = 79
TRACK = 'vnni-pool-paced'
LIMIT = 60000
COOL_NS = 100_000_000
TELEMETRY = 'temperatures.jsonl'
EVENTS = {b'P': 'wake', b'Q': 'parity', b'C': 'cool'}


def observers(h):
    root = Path.home()/'.local/state/strata-observability'
    service = root/'service'
    commands = {
        'strata-observe-exporter.service': ['-m', 'monitoring.sealed', 'serve', str(root/'sealed')],
        'strata-observe-history.service': ['observe.py', 'collect', '--watch', '--picker',
                                           '--key-file', str(root/'native/worker.key')],
    }
    for name, digest in (
        ('monitoring/picker.py', '50f88f1e9c9da91a0d49a59e25b9636dc08a17afabdfe343e0c70b985395ba3b'),
        ('monitoring/sealed.py', '2b0e74709d615ec0dbe8ee98b9310442ada6b9b5df37e01b4cf9e162e9cf01e4'),
        ('observe.py', '2f65dbc95737c19a168e67fa89237825e135c72ea9e6cce5535ab1647636fc4b'),
    ):
        need(h.guard.sha(service/name) == digest, 'unrecognized observer source')
    units = h.guard.units(h.rt.LOCAL_UNIT, *commands)
    result = {}
    for unit, info in units.items():
        pid = int(info['MainPID'])
        owner = h.guard.binding(info)
        need(pid > 1 and h.guard.pidgroup(pid) == owner['group'], 'changed observer cgroup')
        if unit in commands:
            proc = Path('/proc', str(pid))
            argv = (proc/'cmdline').read_bytes().decode().split('\0')
            need((proc/'cwd').resolve() == service and (proc/'exe').resolve() == Path('/usr/bin/python3').resolve()
                 and argv == ['/usr/bin/python3', '-B', *commands[unit], '']
                 and h.rt.cgroup_members(owner['group']) == [pid], 'unrecognized monitoring process')
        result[unit] = (pid, owner['group'], owner, h.rt.identity(pid))
    return result


def scrapes(rows, worker, readers):
    """Match both live halves in one census; an IP or a port alone proves nothing."""
    backend = (IPv4Address('127.0.0.1'), 8080)
    accepted, clients = set(), set()
    for row in rows:
        local, peer = row.key
        need(row.state == 'ESTAB' and row.evidence == 'reported' and row.uid == os.getuid()
             and len(row.owners) == 1 and row.inode and row.cookie and local[0] == peer[0] == backend[0],
             'unattributed connection')
        owner = (row.owners[0][0], row.group)
        if local == backend:
            need(owner == worker and peer[1] not in accepted, 'unbound backend')
            accepted.add(peer[1])
        else:
            need(peer == backend and owner in readers and local[1] not in clients, 'foreground client')
            clients.add(local[1])
    need(accepted == clients and len(clients) <= len(readers), 'unmatched monitoring socket')
    return len(clients)


def idle_observer(h):
    bound = observers(h)
    worker = bound[h.rt.LOCAL_UNIT][:2]
    readers = {v[:2] for k, v in bound.items() if k != h.rt.LOCAL_UNIT}

    def check():
        capture = []
        rows = [r for r in h.guard.sockets(capture=capture) if r.state != 'LISTEN']
        # guard.sockets returns live connections only. Preserve the connected
        # inventory's veto on ambiguous closing states, except TIME-WAIT.
        for line in capture[0].splitlines():
            state = line.removeprefix('tcp').split()[0]
            need(state in (*h.guard._SS_STATES, 'TIME-WAIT'), 'ambiguous socket transition')
        if rows:
            scrapes(rows, worker, readers)
            need(bound == observers(h), 'observer or worker generation drift')
        return avx.quiet(h)

    return check


def schedule(mode):
    for calls in pool.CALLS.values():
        for _ in range(calls):
            yield from ('parity', 'parity', 'parity')
        if mode == 'measure':
            for _ in range(17):
                yield from ('wake', 'wake', 'wake', 'wake', 'wake', 'cool')
    yield 'finish' if mode == 'measure' else 'checked'


def temperature(stage, event, reading, limit):
    row = dict(event=event, ns=time.monotonic_ns(), value=int(reading), max=limit)
    with (stage/TELEMETRY).open('ab') as stream:
        stream.write((json.dumps(row, sort_keys=True)+'\n').encode())
    return row['ns']


def score(rows, llc, manifest):
    result = pool.score(rows, llc, manifest, paced=True)
    result['hot_age'] = {k: rows[1]['cases'][k]['hot_age'] for k in pool.CALLS}
    return result


def invoke(stage, pack, argument, mode, core, idle, sensor, limit, deadline):
    import deep256_host as h

    need((mode, core) in pool.ORDER, 'invalid paced phase')
    cmd = [*avx._sandbox(stage), stage/single.EXE, mode, pack, argument]
    env = dict(PATH='/usr/bin:/bin', LC_ALL='C', HOME=str(stage), TMPDIR=str(stage), CUDA_VISIBLE_DEVICES='')
    expected = schedule(mode)
    next_scan = 0

    def monitor():
        nonlocal next_scan
        now = guard.clock()
        need(now < deadline and not h.cancelled.is_set(), 'paced deadline or cancellation')
        # Full socket, slot, throttle and paging scans are costlier than a pool
        # call. Sample at 100 ms cadence, including waits; read heat every grant.
        if now >= next_scan:
            next_scan = now + .1
            idle()

    def grant(proc, event):
        while True:
            monitor()
            reading = int((sensor/'temp1_input').read_text())
            temperature(stage, 'candidate', reading, limit)
            need(0 < reading < limit, 'CPU outside package temperature limit')
            if reading <= LIMIT:
                break
            time.sleep(.1)
        need(guard.clock() < deadline and not h.cancelled.is_set(), 'expired paced grant')
        temperature(stage, event, reading, limit)
        proc.stdin.write(b'W\n')
        proc.stdin.flush()

    buffer = b''
    payload = None
    with subprocess.Popen(cmd, cwd=stage, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as proc:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    monitor()
                    if not selector.select(.1):
                        continue
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    buffer += chunk
                    need(len(buffer) < 65536, 'oversized paced frame')
                    while b'\n' in buffer:
                        line, buffer = buffer.split(b'\n', 1)
                        event = next(expected, None)
                        need(event is not None and payload is None, 'trailing paced frame')
                        if event in ('checked', 'finish'):
                            payload = down._json(line)
                            temperature(stage, event, 0, limit)
                        else:
                            need(EVENTS.get(line) == event, 'misordered pool request')
                            if event == 'cool':
                                # The writer blocks on the next grant. Use this same
                                # clock for both the wait and its replay witness.
                                temperature(stage, event, 0, limit)
                                time.sleep(COOL_NS/1e9)
                            else:
                                grant(proc, event)
            proc.stdin.close()
            proc.wait(timeout=max(0, deadline-guard.clock()))
            error = proc.stderr.read()
            need(proc.returncode == 0, 'native probe failed: '+error.decode(errors='replace')[-512:])
            need(not buffer and payload is not None and next(expected, None) is None, 'incomplete paced probe')
            return payload
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise


def validate_thermal(path):
    expected = (event for mode, _ in pool.ORDER for event in schedule(mode))
    last = ready = 0
    candidate = limit = None
    with path.open('rb') as stream:
        for line in stream:
            row = down._json(line)
            event, ns, value = row['event'], row['ns'], row['value']
            if limit is None:
                limit = row['max']
            need(line.endswith(b'\n') and set(row) == {'event', 'ns', 'value', 'max'} and
                 type(ns) is int and last <= ns and type(value) is int and type(row['max']) is int and
                 0 < row['max'] == limit <= 80000, 'invalid thermal receipt')
            last = ns
            if event in ('guard', 'candidate'):
                need(0 < value < limit, 'package ceiling violated')
                if event == 'candidate':
                    need(ns >= ready, 'package check before cooldown')
                    candidate = value
                continue
            need(event == next(expected, None) and ns >= ready, 'misordered or premature grant')
            if event in ('wake', 'parity'):
                need(candidate == value and value <= LIMIT, 'wake without fresh cool reading')
                candidate = None
            else:
                need(value == 0 and candidate is None, 'incomplete grant')
                if event == 'cool':
                    ready = ns + COOL_NS
    need(candidate is None and next(expected, None) is None, 'incomplete thermal sequence')


def thermal_evidence(stage):
    path = stage/TELEMETRY
    path.chmod(0o400)
    validate_thermal(path)
    return dict(temperature_sha256=down._digest(path))


def build(run, capture):
    return pool.build(run, capture, issue=ISSUE, track=TRACK, paced_source=Path(__file__).resolve())


def measure(run, digest):
    import deep256_host as h
    return single._measure(run, digest, issue=ISSUE, track=TRACK, inputs=pool._inputs, check_idle=idle_observer(h),
                           check=partial(pool.validate, paced=True), decide=score, order=pool.ORDER, timeout=180,
                           invoke=invoke, evidence=thermal_evidence, temperature=temperature)


def replay(run, digest):
    result = single._replay(run, digest, issue=ISSUE, track=TRACK, decide=score)
    path = run/TRACK/TELEMETRY
    guard.owned(path, mode=0o400)
    need(down._digest(path) == result['temperature_sha256'], 'changed thermal evidence')
    validate_thermal(path)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'measure', 'replay'))
    parser.add_argument('run', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'build':
        need(args.capture and not args.sha256, 'build requires --capture only')
        result = build(args.run, args.capture)
    else:
        need(args.sha256 and not args.capture, 'expected --sha256 only')
        result = (measure if args.action == 'measure' else replay)(args.run, args.sha256)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
