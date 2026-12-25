"""Offline accept reconciliation. Real credential-bearing datagrams; no model or service traffic."""
from contextlib import closing, ExitStack
from dataclasses import replace
import io
import ipaddress
import json
import multiprocessing
import os
from pathlib import Path
import socket
import tempfile
from unittest.mock import patch

import coding_cpu_guard as guard
from coding_cpu_accept import AcceptEvidence
from coding_cpu_router_evidence import RouterEvidence


_NOW = 100_000_000_000
_ACCEPT = _NOW - 1000
_ROUTE = _ACCEPT + 5
_BACKEND, _ROUTER = 'b'*32, 'a'*32
_LEG = (8080, 40001, 10, 20, 220)
_UP = (40001, 8080, 11, 21, 221)
_DOWN = (8090, 40000, 8, 18, 218)


def _send(path, packet):
    data = packet if isinstance(packet, bytes) else json.dumps(packet).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as tx:
        tx.settimeout(2)
        tx.sendto(data, str(path))


def _router(pipe):
    with pipe:
        while (command := pipe.recv()) is not None:
            _send(*command)
            pipe.send(True)


def _packet():
    return dict(version=1, at_ns=_ACCEPT, invocation=_BACKEND, leg=list(_LEG))


def _transport(root):
    # Security of publication, SCM_RIGHTS cleanup and overflow notifications
    # is shared with RouterEvidence; here exercise accept-specific cache rules.
    since = _ACCEPT-10
    with closing(AcceptEvidence(os.getpid(), _BACKEND, root)) as rx, patch.object(guard.time, 'monotonic_ns', return_value=_NOW):
        path = root/rx.name
        for changes in (dict(at_ns=_NOW+1), dict(at_ns=since-1), dict(leg=[8080,8090,10,20,220]),
                        dict(leg=[8080,40001,True,20,220]), dict(leg=[8080,40001,10,20,0]),
                        dict(version=True), dict(invocation=_ROUTER), dict(pid=os.getpid())):
            _send(path, {**_packet(), **changes}); rx.collect(since)
            assert not rx.records, changes
        _send(path, b'{"version":1,'+json.dumps(_packet()).encode()[1:]); rx.collect(since)
        assert not rx.records
        _send(path, _packet()); rx.collect(since)
        assert rx.take(_LEG).leg == _LEG and rx.take(_LEG) is None
        _send(path, _packet()); rx.collect(since)
        assert rx.take(_LEG) is None, 'consumed accept replayed'
        _send(path, b'x'*513); rx.collect(since)
        assert rx.degraded and not rx.records
    assert not path.exists()


def _scope(g):
    def active(**kw):
        return guard._SocketSample(g, kw.pop('primary', g.engine), kw.pop('idle', False), kw.pop('router_only', False)).accept_receiver
    assert active() is g.batch['accept_monitor']
    assert active(idle=True) is None and active(router_only=True) is None
    assert active(primary={**g.engine, 'invocation': 'c'*32}) is None
    for attr, value in (('warming', True), ('qualification', False), ('admitted', False), ('leased', False),
                        ('transition', (guard.IQ, guard.SC)), ('selected', guard.SC), ('expected_entry', {}),
                        ('router', {**g.router, 'invocation':'c'*32})):
        with patch.object(g, attr, value):
            assert active() is None, attr
    with patch.dict(g.batch, arm='B'):
        assert active() is None


def _case(root, case, failure, router, pipe):
    engine = os.getpid()
    worker, own, other = max(engine, router)+1_000_000, max(engine, router)+1_000_001, max(engine, router)+1_000_002
    candidate = case.startswith('candidate_')
    unit = guard.engine_unit(guard.ACCEPT if candidate else guard.IQ)
    groups = {router:'/unit/'+guard.ROUTER, engine:'/unit/'+unit, worker:'/worker', own:'/worker', other:'/foreign'}
    proc, cg = root/'proc', root/'cg'
    info = {}
    for pid in groups:
        p = proc/str(pid)
        (p/'fd').mkdir(parents=True); (p/'ns').mkdir(); (p/'ns/net').symlink_to('net:[42]')
        if pid in (engine, router):
            name = groups[pid].split('/')[-1]
            info[name] = dict(Id=name, LoadState='loaded', ActiveState='active', ControlGroup=groups[pid],
                              MainPID='0' if pid == engine else str(pid), InvocationID=_BACKEND if pid == engine else _ROUTER)
            group = cg/groups[pid][1:]; group.mkdir(parents=True); (group/'cgroup.procs').write_text(str(pid))
    (proc/'self').symlink_to(str(own))
    loop = ipaddress.IPv4Address('127.0.0.1')
    def row(pid, lp, pp, fd, ino):
        stale = ino == 20 and case != 'live' and not candidate or ino == 21 and case == 'both_stale'
        path = proc/str(pid)/'fd'/str(fd)
        if not stale or case == 'reused':
            path.symlink_to('socket:[999]' if stale else f'socket:[{ino}]')
        return guard._Socket('LISTEN' if pp is None else 'ESTAB', (loop,lp), (loop,pp), ((pid,fd),),
                             ino, ino+200, os.getuid(), groups[pid], 'reported')
    rows = [row(router,8090,None,6,16), row(engine,8080,None,7,17), row(router,8090,40000,8,18),
            row(other if case == 'foreign_worker' else worker,40000,8090,9,19),
            row(engine,8080,40001,10,20), row(router,40001,8080,11,21)]
    if case in ('no_owner', 'no_owner_no_reverse'):
        rows[4] = replace(rows[4], owners=(), evidence='absent')
    if case in ('no_reverse', 'no_owner_no_reverse'):
        rows.pop()
    if case == 'no_picker_peer':
        rows.pop(3)
    if case == 'ambiguous_tuple':
        rows.append(rows[4])
    if case == 'ambiguous_cookie':
        rows[0] = replace(rows[0], cookie=rows[4].cookie)
    if case == 'not_literal':
        alt = ipaddress.IPv4Address('127.0.0.2')
        rows[4] = replace(rows[4], local=(alt,8080)); rows[5] = replace(rows[5], peer=(alt,8080))
    g = guard.Campaign(root, initial_preset=guard.IQ, qualification=True)
    g.self_start, g.workers = own, {worker:worker}
    g.selected, g.admitted, g.leased = guard.IQ, True, True
    connected = dict(local_port=40000, peer_port=8090, fd=9, inode=19, cookie=219, ack_ns=_ACCEPT-5)
    w = dict(grant_id=1, pid=worker, start_ticks=worker, open_ns=_ACCEPT-10, close_ns=None, connected=connected)
    if case == 'split_grant':
        w['open_ns'] = _ACCEPT+1  # covers the router send, NOT the earlier accept
    if case == 'late_ack':
        connected['ack_ns'] = _ROUTE+1
    if case == 'no_worker_proof':
        del w['connected']
    if case == 'other_connection':
        connected['cookie'] += 1
    if case == 'closed_grant':
        w['close_ns'] = _NOW-1
    g.batch = dict(arm='D', start_ns=_ACCEPT-50, windows=[w], grant_deferrals=[])
    g.stream = io.StringIO()
    enumerated = False
    def inventory(**kw):
        nonlocal enumerated
        if kw == {'listener':8080}:
            return [rows[1]]
        assert not kw and not enumerated, (case, 'retried inventory')
        enumerated = True
        if case == 'changed_namespace':
            path = proc/str(engine)/'ns/net'
            path.unlink(); path.symlink_to('net:[43]')
        if case == 'changed_group':
            groups[engine] = '/foreign'
        return rows
    def units(*names):
        return {k:({**info[k], 'InvocationID':'f'*32} if case == 'changed_invocation' and enumerated and k == unit
                   else info[k]) for k in names}
    def ticks(pid):
        return pid + (pid == engine and enumerated and case == 'changed_process'), 0
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(guard, CG=cg, _SOCKET_PROC=proc, sockets=inventory,
                                          procstat=ticks, pidgroup=groups.__getitem__, units=units))
        stack.enter_context(patch.object(guard.time, 'monotonic_ns', return_value=_NOW))
        g.engine, g.router = guard.binding(info[unit]), guard.binding(info[guard.ROUTER])
        g.original = dict(engine=dict(g.engine), router=dict(g.router))
        if candidate:
            g.selected, g.loaded_accept, g.candidate = guard.ACCEPT, True, g.engine
            g.terminal = g.candidate_terminal = {'invocation':_BACKEND}
            g.batch.update(live_cookies=set(), accept_joins=[])
        g.router_source = guard._router_source(info[guard.ROUTER], g.router)
        rx = g.batch['accept_monitor'] = stack.enter_context(closing(guard.BackendAcceptObserver(g.engine, root)))
        rr = g.router_evidence = stack.enter_context(closing(RouterEvidence(root)))
        if case == 'closed':
            _scope(g)
        route = dict(version=1, invocation=_ROUTER, generation=_BACKEND, at_ns=_ROUTE, up=list(_UP), down=list(_DOWN))
        if candidate and case != 'candidate_legacy':
            route.update(version=2, purpose='metadata' if case=='candidate_metadata' else 'dispatch')
        def send_child(path, packet):
            pipe.send((path,packet)); assert pipe.poll(3) and pipe.recv()
        if case == 'wrong_route':
            route['down'][3] += 1
        if case not in ('no_route', 'live'):
            send_child(root/rr.name, route)
        packet = _packet()
        if case.startswith('leg_'):
            packet['leg'][int(case[-1])] += 1
        if case == 'previous_batch':
            packet['at_ns'] = g.batch['start_ns']-1
        if case == 'previous_invocation':
            packet['invocation'] = 'c'*32
        if case == 'foreign_sender':
            send_child(root/rx.name, packet)
        elif case not in ('no_accept','live'):
            _send(root/rx.name, packet)
        if case == 'duplicate':
            _send(root/rx.name, packet)
        stack.enter_context(patch.object(os, 'getpid', return_value=own))
        if case == 'unreadable_fd':
            original = os.readlink
            def denied(path, **kwargs):
                if path == proc/str(engine)/'fd'/'10':
                    raise PermissionError('private path')
                return original(path, **kwargs)
            stack.enter_context(patch.object(os, 'readlink', new=denied))
        try:
            result = g._connections(g.engine)
        except guard.GuardError as e:
            assert failure and failure in str(e), (case, str(e))
        else:
            assert not failure and sorted(c['port'] for c in result) == [8080,8090], case
        events = [json.loads(line) for line in g.stream.getvalue().splitlines()]
        accepts = [e for e in events if e['event'] == 'backend_accept_matched']
        assert len(accepts) == rx.matched == rr.matched == int(not failure and case not in
               ('live','candidate_metadata','candidate_legacy')), case
        if case == 'candidate_dispatch':
            assert accepts[0]['evidence_kind']=='live_fd' and rx.take(_LEG) is not None
            assert rr.take(router, _ROUTER, _BACKEND, _UP) is not None, 'live join consumed the stale-FD recovery'
        if accepts:
            e, = accepts
            assert e['owner_evidence'] == 'reported' and e['reverse_row_present'] and e['leg'] == list(_LEG)
            assert e['grant_id'] == 1 and e['worker_pid'] == worker and e['backend_pid'] == engine
            assert e['accept_at_ns'] == _ACCEPT and e['received_ns'] <= e['start_ns'] <= e['attributed_ns']
        assert '127.0.0.' not in g.stream.getvalue()
        if failure:
            assert any(e['event'] == 'socket_attribution_failure' for e in events), case


def self_check():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _transport(root)
        ctx = multiprocessing.get_context('fork')
        parent, child = ctx.Pipe()
        tx = ctx.Process(target=_router, args=(child,)); tx.start(); child.close()
        try:
            unmatched = 'without matching authenticated accept'
            cases = dict(closed=None, reused=None, both_stale=None, live=None, no_accept=unmatched,
                         candidate_dispatch=None, candidate_metadata=None, candidate_legacy=None,
                         no_owner='holds socket inode', no_reverse='missing reverse', no_owner_no_reverse='missing reverse',
                         no_picker_peer='missing reverse', ambiguous_tuple='ambiguous reverse',
                         ambiguous_cookie='ambiguous backend accept', not_literal='FileNotFoundError',
                         no_route='lacks matching authenticated route', wrong_route='lacks exact accepted picker socket',
                         foreign_worker='outside allowed role', split_grant='one worker grant', late_ack='matching connected',
                         no_worker_proof='matching connected', other_connection='differs from connected proof',
                         closed_grant='outside allowed role', changed_process='FileNotFoundError',
                         changed_namespace='network namespace differs', changed_group='outside allowed role',
                         unreadable_fd='PermissionError',
                         changed_invocation='generation differs', foreign_sender=unmatched, previous_batch=unmatched,
                         previous_invocation=unmatched, duplicate=unmatched)
            cases.update({f'leg_{i}':unmatched for i in range(5)})
            for case, failure in cases.items():
                directory = root/case; directory.mkdir(mode=0o700)
                _case(directory, case, failure, tx.pid, parent)
        finally:
            parent.send(None); parent.close(); tx.join(3)
            if tx.is_alive():
                tx.kill(); tx.join(); raise AssertionError('router fixture did not exit')
            assert tx.exitcode == 0
