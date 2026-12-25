"""Offline fixed-IQ router evidence regressions. No system services or inference."""
from contextlib import ExitStack
import io
import ipaddress
import json
import os
from pathlib import Path
import socket
import stat
import tempfile
from unittest.mock import patch

import coding_cpu_guard as guard
import coding_cpu_router_evidence as evidence


_NOW = 100_000_000_000
_AT = _NOW - 1_000_000_000
_ROUTER, _ENGINE = 'a'*32, 'b'*32
_UP = [40001, 8080, 11, 21, 221]
_DOWN = [8090, 40000, 8, 18, 218]


def _packet():
    return dict(version=1, at_ns=_AT, invocation=_ROUTER, generation=_ENGINE, up=list(_UP), down=list(_DOWN))


def _transport(root):
    path = root/evidence._NAME
    public = root/'public'
    public.mkdir(); public.chmod(0o750)
    try:
        evidence.RouterEvidence(public)
    except PermissionError:
        assert not list(public.iterdir())
    else:
        raise AssertionError('accepted nonprivate runtime directory')
    path.symlink_to('not-a-socket')
    try:
        evidence.RouterEvidence(root)
    except FileExistsError:
        assert path.is_symlink() and os.readlink(path) == 'not-a-socket'
    else:
        raise AssertionError('adopted occupied evidence pathname')
    path.unlink()
    rx = evidence.RouterEvidence(root)
    tx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    pid = os.getpid()
    def collect(expected=pid):
        rx.collect(expected, _ROUTER, _ENGINE, 1)
    def send(obj):
        tx.sendto(json.dumps(obj).encode(), str(path))
    def take():
        return rx.take(pid, _ROUTER, _ENGINE, tuple(_UP))
    try:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        with patch.object(evidence.time, 'monotonic_ns', return_value=_NOW):
            send(_packet()); collect(); r = take()
            assert r.at_ns == _AT and r.down == tuple(_DOWN) and not take()
            # Actual SCM_CREDENTIALS is attached by the kernel; neither a JSON
            # PID nor a claimed invocation can substitute for its PID/UID/GID.
            send(_packet()); collect(expected=pid+1)
            assert not rx.records
            for changes in (dict(pid=pid), dict(version=True), dict(invocation=_ENGINE), dict(generation=_ROUTER),
                            dict(at_ns=_NOW+1), dict(at_ns=_NOW-evidence._DELIVERY_NS-1),
                            dict(up=[40001,8080,True,21,221]), dict(down=[8090,40000,8,18,0])):
                send({**_packet(), **changes}); collect(); assert not take(), changes
            dup = json.dumps(_packet()).replace('"version":', '"version":9,"version":')
            tx.sendto(dup.encode(), str(path)); collect(); assert not take()
            send(_packet()); collect()
            tx.sendto(b'x'*(evidence._MAX_BYTES + 1), str(path)); collect(); assert not take()
            send(_packet()); collect()
            with patch.object(evidence.time, 'monotonic_ns', return_value=_NOW+evidence._RETAIN_NS):
                collect(); assert not take()
            with patch.object(evidence, '_CAPACITY', 2):
                for n in range(3):
                    p = _packet(); p['up'][0] += n; send(p); collect()
                assert not rx.records
            ck = evidence._UCRED.pack
            for ancillary, flags in (([], 0), ([(socket.SOL_SOCKET, socket.SCM_CREDENTIALS,
                    ck(pid, os.getuid()+1, os.getgid()))], 0), ([(socket.SOL_SOCKET, socket.SCM_CREDENTIALS,
                    ck(pid, os.getuid(), os.getgid()+1))], 0), ([(socket.SOL_SOCKET, socket.SCM_CREDENTIALS,
                    ck(pid, os.getuid(), os.getgid())), (socket.SOL_SOCKET, evidence._RXQ_OVFL, b'\1\0\0\0')], 0),
                    ([], socket.MSG_CTRUNC)):
                with patch.object(rx, 'sock') as mocked:
                    mocked.recvmsg.side_effect = [(json.dumps(_packet()).encode(), ancillary, flags, ''), BlockingIOError()]
                    collect(); assert not take()
    finally:
        tx.close()
        rx.close()
    assert not path.exists()
    rx = evidence.RouterEvidence(root)
    path.unlink(); path.write_text('replacement')
    try:
        rx.close()
    except RuntimeError:
        assert path.read_text() == 'replacement'
    else:
        raise AssertionError('replaced pathname not detected')
    path.unlink()


def _attribution(root, case, failure=None):
    # Use the real sender and kernel credentials, but synthetic units, TCP
    # inventory, /proc links, and clock. Keep coordinator distinct from sender.
    actual = os.getpid()
    router = actual + (4 if case == 'credential' else 0)
    own, engine, worker, other = actual+1, actual+2, actual+3, actual+5
    iq = guard.IQ+'.service'
    groups = {router:'/units/'+guard.ROUTER, engine:'/units/'+iq, own:'/harness', worker:'/harness', other:'/harness'}
    units = {}
    for pid, name, inv in ((router, guard.ROUTER, _ROUTER), (engine, iq, _ENGINE)):
        units[name] = dict(Id=name, LoadState='loaded', ActiveState='active', InvocationID=inv,
                           ControlGroup=groups[pid], MainPID=str(pid))
        cg = root/'cg'/groups[pid][1:]; cg.mkdir(parents=True); (cg/'cgroup.procs').write_text(str(pid))
    proc = root/'proc'
    for pid in groups:
        p = proc/str(pid); (p/'fd').mkdir(parents=True); (p/'ns').mkdir(); (p/'ns/net').symlink_to('net:[55]')
    (proc/'self').symlink_to(str(own))
    loop = ipaddress.IPv4Address('127.0.0.1')
    writer = other if case in ('other_worker', 'foreign_with_receipt') else worker
    def row(pid, lp, pp, fd, ino):
        owners, state = ((pid, fd),), 'reported'
        if ino == 21 and case in ('malformed','absent'):
            owners, state = (), case
        if ino == 20 and case == 'absent_backend_no_reverse':
            owners, state = (), 'absent'
        if ino == 19 and case == 'mixed_recovered':
            owners, state = (), 'absent'
        if ino != 21 or case == 'open_fd':
            link = proc/str(pid)/'fd'/str(fd)
            link.symlink_to(f'socket:[{ino + (case == "stale_down" and ino == 18)}]')
        elif case != 'closed_fd':
            (proc/str(pid)/'fd'/str(fd)).symlink_to('socket:[888]')
        return guard._Socket('ESTAB' if pp else 'LISTEN', (loop,lp), (loop,pp), owners,
                             ino, ino+200, os.getuid(), groups[pid], state)
    rows = [row(router,8090,None,6,16), row(engine,8080,None,7,17), row(router,8090,40000,8,18),
            row(writer,40000,8090,9,19), row(engine,8080,40001,10,20), row(router,40001,8080,11,21)]
    if case in ('no_worker_reverse', 'no_backend_reverse'):
        rows = [r for r in rows if r.inode != (19 if case == 'no_worker_reverse' else 20)]
    if case == 'absent_backend_no_reverse':
        rows = [r for r in rows if r.inode != 21]
    if case == 'no_down':
        rows = [r for r in rows if r.inode not in (18,19)]
    packet = _packet()
    if case.startswith(('up_', 'down_')):
        leg, i = case.split('_'); packet[leg][int(i)] += 1
    if case in ('invocation', 'generation'):
        packet[case] = 'c'*32
    if case == 'old_packet':
        packet['at_ns'] = _NOW-evidence._DELIVERY_NS-1
    if case == 'old_batch':
        packet['at_ns'] = _AT-101
    g = guard.Campaign(root, initial_preset=guard.IQ, allow_switch=(case == 'disabled'))
    g.self_start = own
    g.workers = {worker:worker, other:other}
    g.selected, g.admitted, g.leased = guard.IQ, True, True
    windows = [dict(pid=worker,open_ns=_AT-50,close_ns=None)]
    if case == 'split_grant':
        windows[0]['close_ns'] = _AT+1
        windows.append(dict(pid=worker,open_ns=_AT+2,close_ns=None))
    if case == 'other_worker':
        windows.append(dict(pid=other,open_ns=_AT+2,close_ns=None))
    g.batch = dict(arm='C' if case != 'other_worker' else 'D', start_ns=_AT-100, windows=windows)
    g.stream = io.StringIO()
    enumerated = False
    clock = _NOW
    def inventory(**kw):
        nonlocal enumerated
        if case == 'mixed_recovered' and 'pair' in kw:
            pair = set(kw['pair'])
            return [r for r in rows if {r.local[1], r.peer[1]} == pair]
        assert not kw, 'reported FD case must not be repaired with a later ss snapshot'
        enumerated = True
        return rows
    def info(*names):
        result = {n:dict(units[n]) for n in names}
        if enumerated and case == 'engine_restart':
            result[iq]['InvocationID'] = 'c'*32
        return result
    def ticks(pid):
        nonlocal clock
        if enumerated and case == 'close_during_lookup' and clock == _NOW:
            windows[0]['close_ns'] = clock+1
            clock += 2
        return pid + (pid == router and enumerated and case == 'router_restart'), 0
    path = root/evidence._NAME
    with ExitStack() as stack:
        rx = g.router_evidence = evidence.RouterEvidence(root); stack.callback(rx.close)
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as tx:
            tx.sendto(json.dumps(packet).encode(), str(path))
        stack.enter_context(patch.multiple(guard, _SOCKET_PROC=proc, CG=root/'cg', sockets=inventory, units=info,
                                          procstat=ticks, pidgroup=groups.__getitem__))
        stack.enter_context(patch.object(os, 'getpid', return_value=own))
        stack.enter_context(patch.object(guard.time, 'monotonic_ns', new=lambda: clock))
        if case == 'unreadable_fd':
            original = os.readlink
            def denied(path, **kwargs):
                if path == proc/str(router)/'fd'/'11':
                    raise PermissionError('secret')
                return original(path, **kwargs)
            stack.enter_context(patch.object(os, 'readlink', new=denied))
        g.engine, g.router = guard.binding(units[iq]), guard.binding(units[guard.ROUTER])
        g.router_source = guard._router_source(units[guard.ROUTER], g.router)
        g.original = dict(router=dict(g.router),engine=dict(g.engine))
        try:
            conns = g._connections(g.engine, idle=case == 'quiet')
        except guard.GuardError as exc:
            assert failure and failure in str(exc), (case, str(exc))
        else:
            assert not failure and {r['port'] for r in conns} == {8080,8090}, case
        events = [json.loads(line) for line in g.stream.getvalue().splitlines()]
        events = [event for event in events if event['event'] not in ('grant_epoch_census', 'first_failure')]
        assert all(v not in g.stream.getvalue() for v in ('127.0.0.1', 'secret'))
        if failure:
            assert events[-1]['event'] == 'socket_attribution_failure' and rx.matched == 0, case
        else:
            assert rx.received == 1 and events[0]['event'] == 'router_evidence_received'
            if case == 'open_fd':
                assert rx.matched == 0
            else:
                receipt, = [e for e in events if e['event'] == 'router_evidence_matched']
                assert rx.matched == 1 and receipt['event'] == 'router_evidence_matched'
                assert receipt['worker_pid'] == worker and receipt['up'] == _UP and receipt['down'] == _DOWN
                assert receipt['grant_open_ns'] <= receipt['receipt_at_ns'] <= receipt['start_ns'] <= receipt['end_ns']


def receiver_self_check():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _transport(root)
        cases = dict(closed_fd=None, reused_fd=None, open_fd=None, disabled='reported FD', quiet='outside allowed role',
                     no_worker_reverse='missing reverse', no_backend_reverse='missing reverse',
                     absent_backend_no_reverse='missing reverse',
                     mixed_recovered=None, foreign_with_receipt='outside allowed role',
                     no_down='lacks an owned picker leg', stale_down='reported FD', absent='holds socket inode',
                     malformed='malformed socket', split_grant='one worker grant', other_worker='one worker grant',
                     close_during_lookup='one worker grant', unreadable_fd='PermissionError',
                     router_restart='reported FD', engine_restart='generation differs')
        cases.update({k:'without matching authenticated receipt' for k in
                      ('credential','invocation','generation','old_packet','old_batch','up_0','up_2','up_3','up_4')})
        cases.update({f'down_{i}':'lacks exact accepted picker socket' for i in (1,2,3,4)})
        for case, failure in cases.items():
            directory = root/case; directory.mkdir(mode=0o700)
            _attribution(directory, case, failure)
