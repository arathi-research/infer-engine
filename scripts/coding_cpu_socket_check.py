"""Deterministic, offline TCP ownership fixtures for bench-coding-cpu --self-check."""
import io
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import coding_cpu_guard as guard


def _case(root, case, expected):
    own = os.getpid()
    router, engine, worker, unknown = range(own+1, own+5)
    iq_unit = guard.IQ+'.service'
    groups = {router: '/service/'+guard.ROUTER, engine: '/service/'+iq_unit,
              own: '/harness', worker: '/harness', unknown: '/foreign'}
    proc, cg = root/'proc', root/'cg'
    rows = {}
    for pid, group in groups.items():
        (proc/str(pid)/'fd').mkdir(parents=True)
        ns = proc/str(pid)/'ns'; ns.mkdir()
        (ns/'net').symlink_to('net:[8]' if case == 'wrong_namespace' and pid == worker else 'net:[7]')
        if pid in (router, engine):
            unit = group.rsplit('/', 1)[1]
            path = cg/group.lstrip('/'); path.mkdir(parents=True)
            # Exercise recursion: the service process is in a child cgroup.
            (path/'cgroup.procs').write_text('')
            (path/'child').mkdir(); (path/'child/cgroup.procs').write_text(str(pid)+'\n')
            rows[unit] = dict(Id=unit, ControlGroup=group, InvocationID='a'*32,
                              LoadState='loaded', ActiveState='active')
    (proc/'self').symlink_to(str(own))
    groups[engine] += '/child'; groups[router] += '/child'
    inodes = [(router, 6, 16), (engine, 7, 17), (router, 8, 18), (worker, 9, 19),
              (engine, 10, 20), (router, 11, 21)]
    for pid, fd, inode in inodes:
        if case == 'no_fd' and pid == worker:
            inode += 100
        (proc/str(pid)/'fd'/str(fd)).symlink_to(f'socket:[{inode}]')

    g = guard.Campaign(root)
    g.self_start = own
    g.workers[worker] = worker
    window = dict(pid=worker, open_ns=0, close_ns=None)
    g.batch = dict(windows=[window]); g.stream = io.StringIO()
    canary, remote = 'Bearer-DO-NOT-RECORD', '198.51.100.99'
    uid = os.getuid()
    def line(state, local, peer, pid, fd, inode, *, report=True, cookie=None, malformed=False):
        owners = f'users:(("{canary}",pid={pid},fd={fd})'+(',broken' if malformed else '')+') ' if report else ''
        return f'{state} 0 0 {local} {peer} {owners}uid:{uid} ino:{inode} sk:{cookie or inode:x} cgroup:{groups[pid]} <->'

    calls = []
    def command(program, flags, query):
        assert program == 'ss' and flags in ('-HantpeO', '-HlntpeO')
        calls.append((flags, query))
        second = len(calls) > 1
        listener = line('LISTEN', '*:8090', '*:*', router, 6, 16, report=case != 'listener')
        if flags == '-HlntpeO':
            assert 'sport = :8090' in query
            return listener
        backend = line('LISTEN', '0.0.0.0:8080', '0.0.0.0:*', engine, 7, 17)
        endpoint = remote if case == 'remote' else '127.0.0.1'
        client = worker
        if case == 'unknown_pid' or (case == 'conflict' and second):
            client = unknown
        accepted = line('ESTAB', '127.0.0.1:8090', endpoint+':40000', router, 8, 18)
        outbound = line('ESTAB', endpoint+':40000', '127.0.0.1:8090', client, 9, 19,
                        report=case in ('unknown_pid', 'quiet', 'malformed') or (case == 'conflict' and second),
                        cookie=333 if case == 'cookie' and second else 19, malformed=case == 'malformed')
        if case == 'conflict' and second:  # Keep the same exact kernel socket metadata.
            outbound = outbound.replace('cgroup:/foreign', 'cgroup:/harness')
        pair = [accepted, outbound]
        if case == 'no_reverse' or (second and case == 'vanished'):
            pair = [outbound] if case == 'no_reverse' else [accepted]
        if case == 'closed_window' and second:
            window['close_ns'] = guard.time.monotonic_ns()
        upstream = [line('ESTAB', '127.0.0.1:8080', '127.0.0.1:40001', engine, 10, 20),
                    line('ESTAB', '127.0.0.1:40001', '127.0.0.1:8080', router, 11, 21,
                         report=case != 'upstream')]
        if case == 'closing_reverse':
            # The other tuple occurs in the same ss dump but is not an active peer.
            upstream[1] = upstream[1].replace('ESTAB', 'TIME-WAIT', 1)
        if case == 'orphan_upstream':
            return '\n'.join([listener, backend, *upstream])
        if second:
            assert ':40000' in query or (case == 'upstream' and ':40001' in query)
            return '\n'.join(upstream if ':40001' in query else pair)
        return '\n'.join([listener, backend, *pair, *upstream])

    def units(*names):
        return {name: {**rows[name], 'InvocationID': 'b'*32} if case == 'invocation' and calls
                else rows[name] for name in names}

    reads = []
    def stat(pid):
        reads.append(pid)
        return pid + (case == 'start_ticks' and pid == worker and reads.count(worker) > 1), 0

    real_readlink = os.readlink
    def link(path):
        if case == 'unreadable' and Path(path).parent == proc/str(worker)/'fd':
            raise PermissionError(canary+' '+remote)
        return real_readlink(path)

    with patch.multiple(guard, CG=cg, _SOCKET_PROC=proc, cmd=command, units=units,
                        procstat=stat, pidgroup=groups.__getitem__), patch.object(os, 'readlink', link):
        g.router = guard.binding(rows[guard.ROUTER]); primary = guard.binding(rows[iq_unit])
        if case == 'closing_reverse':
            from coding_cpu_destroy import DestroyEvidence
            g.batch.update(destroy_monitor=DestroyEvidence(), source_cookies=[])
        try:
            if case == 'listener':
                assert g._router_listener() == g.router
            else:
                conns = g._connections(primary, idle=(case == 'quiet'))
                assert {row['port'] for row in conns} == {8080, 8090}
                assert next(row['client_pids'] for row in conns if row['port'] == 8090) == [worker]
        except guard.GuardError as exc:
            assert expected and expected in str(exc), (case, str(exc))
        else:
            assert expected is None, case
        finally:
            if 'destroy_monitor' in g.batch:
                g.batch['destroy_monitor'].close()

    raw = g.stream.getvalue()
    assert canary not in raw and remote not in raw and '127.0.0.1' not in raw
    events = [json.loads(s) for s in raw.splitlines()]
    if case == 'closing_reverse':
        failure, detail = events
        assert failure['reason'] == 'missing reverse socket row' and not failure['reverse_row_present']
        assert detail['event'] == 'backend_close_diagnostic' and detail['reverse_closing_states_in_dump'] == ['TIME-WAIT']
        assert len(calls) == 1  # not a second ss dump fishing for a peer
        return
    if expected:
        failure, = events
        assert failure['event'] == 'socket_attribution_failure' and failure['start_ns'] <= failure['end_ns']
        assert {'role', 'port', 'state', 'inode', 'cookie', 'local_loopback', 'peer_loopback',
                'reverse_row_present', 'pids', 'owner_evidence'} <= failure.keys()
        if case == 'no_reverse':
            assert not failure['reverse_row_present'] and failure['inode'] == 19
        if case == 'malformed':
            assert failure['owner_evidence'] == 'malformed' and len(calls) == 1
    else:
        assert all(e['event'] == 'socket_attribution_recovered' for e in events) and len(calls) >= 2
        target = 'picker_listener' if case == 'listener' else 'backend_client' if case == 'upstream' else 'picker_client'
        recovery, = [e for e in events if e['role'] == target]
        assert recovery['pids'] == [router if case in ('listener', 'upstream') else worker]
        assert recovery['reverse_row_present'] == (case != 'listener')


def socket_self_check():
    cases = {'worker': None, 'listener': None, 'upstream': None,
             'cookie': 'changed generation', 'vanished': 'vanished',
             'unknown_pid': 'outside allowed role', 'quiet': 'outside allowed role',
             'start_ticks': 'PID generation changed', 'closed_window': 'continuous worker window',
             'invocation': 'unit generation differs', 'wrong_namespace': 'network namespace differs',
             'no_reverse': 'missing reverse', 'remote': 'non-loopback', 'malformed': 'malformed socket',
             'closing_reverse': 'missing reverse',
             'unreadable': 'PermissionError', 'conflict': 'conflicting owners', 'no_fd': 'holds socket inode',
             'orphan_upstream': 'lacks an owned picker leg'}
    with tempfile.TemporaryDirectory() as tmp:
        for case, expected in cases.items():
            _case(Path(tmp)/case, case, expected)
