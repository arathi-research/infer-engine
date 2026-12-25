"""Offline grant turnover, same-FD attribution and cancellation regressions."""
from multiprocessing import active_children
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
import urllib.request
from unittest.mock import patch

import coding_cpu_grant as grants
import coding_cpu_guard as guard
import coding_cpu_schedule as schedule


class _Peer(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def do_POST(self):
        assert self.rfile.read(int(self.headers['Content-Length'])) == b'fixture'
        self.send_response(200)
        self.send_header('Content-Length', '1')
        self.end_headers()
        self.wfile.write(b'7')
        self.wfile.flush()
        self.connection.shutdown(socket.SHUT_WR)

    def log_message(self, *args):
        pass


class _Server(ThreadingHTTPServer):
    def close_request(self, request):
        super().close_request(request)
        self.peer_closed.set()


# Module-level target: pickleable under the actual scheduler's spawn context.
def _child(pipe, args, key, config, instrumented, context_job, campaign_token):
    arm, _, job, _, _ = args
    port, entered, checked, mode = config
    gate = grants.WorkerGate(pipe, time.monotonic()+15, port)
    try:
        pipe.send(('ready', None))
        assert pipe.recv() == 'episode'
        if mode == 'eof':
            pipe.send(('enter', 'gpu'))
            assert pipe.recv()[0] == 'gpu'
            return
        if mode == 'deadline':
            gate.deadline = time.monotonic() - 1
            pipe.send(('enter', 'gpu'))
            try:
                gate.recv(gate.deadline)
            except RuntimeError:
                pipe.send(('error', 'dispatch deadline'))
                return
            raise AssertionError('accepted expired deadline')
        if job != 'old':
            assert entered.wait(15)
        if job == 'check':
            with gate('check'):
                pass
            checked.set()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), grants.AttributedHTTP(gate))
        for _ in range(2 if job == 'old' else 1):
            with gate('gpu'):
                req = urllib.request.Request(f'http://127.0.0.1:{port}/', data=b'fixture')
                with opener.open(req, timeout=10) as response:
                    assert response.version == 10 and response.read() == b'7'
                    gate.completed(time.monotonic_ns())
                assert gate.grant is not None  # HTTP/1.0 peer has closed independently
        pipe.send(('result', dict(verdict_at=time.monotonic())))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass  # an abort under test closed the private pipe first
    finally:
        pipe.close()


def _reject(fn):
    try:
        fn()
    except (RuntimeError, OSError):
        return
    raise AssertionError('accepted invalid worker socket/grant proof')


class _FixtureGuard(guard.Campaign):
    def __init__(self, root, arm, server, config, exhaustive):
        super().__init__(root, initial_preset=guard.IQ, allow_switch=False)
        self.batch = dict(arm=arm, windows=[], open={}, start_ns=time.monotonic_ns(), grant_deferrals=[])
        self.server, self.config, self.exhaustive = server, config, exhaustive
        self.exit_census = threading.Event()
        self.census = None
        self.census_errors = []

    def worker_connected(self, pid, packet):
        port, entered, _, mode = self.config
        def accept(p):
            super(_FixtureGuard, self).worker_connected(pid, p, expected_port=port)
        w = self.batch['open'][pid]
        first = self.census is None
        if first and self.exhaustive:
            local, fd = packet[1], packet[3]
            for i, value in ((0, packet[0]+1), (2, port+1), (3, 999999), (4, packet[4]+1), (5, packet[5]^1)):
                p = list(packet); p[i] = value
                _reject(lambda: accept(tuple(p)))
            w['start_ticks'] += 1
            _reject(lambda: accept(packet))
            w['start_ticks'] -= 1
            rows = guard.sockets(pair=(local, port))
            row, = [r for r in rows if r.local[1] == local]
            assert row.cookie == packet[5] and (pid, fd) in row.owners
            self.observe_leg(self.batch, row, pid, packet[-1], time.monotonic_ns())
        accept(packet)
        if first and self.exhaustive:
            _reject(lambda: accept(packet))
            self.observe_leg(self.batch, row, pid, packet[-1], time.monotonic_ns())
        if first:
            def census():
                try:
                    self._connections(None)
                except BaseException as exc:
                    self.census_errors.append(exc)
            self.census = threading.Thread(target=census)
            self.census.start()
            assert entered.wait(10), 'census failed to take grant fence'


class _Turnover(schedule.GrantTransitions):
    def service(self):
        super().service()
        g = self.guard
        _, entered, checked, mode = g.config
        if g.exit_census.is_set() or not self.queue or not entered.is_set() or not checked.is_set():
            return
        if 'old' not in self.releasing or 'check' in self.tickets.owners['check']:
            return
        waiting = self.tickets.owners['gpu'] | set(self.tickets.queues['gpu'])
        if not {'next', 'check'} <= waiting:
            return
        if g.batch['arm'] == 'D' and {i[1] for i in self.queue if i[0] == 'open' and i[3] is not None} != {'next','check'}:
            return
        assert len(g.batch['windows']) == 1 and g.batch['windows'][0]['close_ns'] is None
        assert g.grant_fence.locked() and any(item[3] is not None for item in self.queue)
        assert g.server.peer_closed.wait(3), 'HTTP peer could not close during held worker grant'
        g.exit_census.set()


def _cycle(root, arm, server, cycle, mode='turnover'):
    ctx = schedule.get_context('spawn')
    config = server.server_port, ctx.Event(), ctx.Event(), mode
    server.peer_closed.clear()
    g = _FixtureGuard(root, arm, server, config, exhaustive=cycle == 0)
    # The only fake census is its timing: the real Campaign lock brackets its
    # entire observe, while the actual scheduler, worker pipes and sockets run.
    def census(sample):
        epoch = [(w['grant_id'], w['close_ns']) for w in g.batch['windows']]
        config[1].set()
        assert g.exit_census.wait(12), 'GPU transitions blocked check-lane progress'
        assert epoch == [(w['grant_id'], w['close_ns']) for w in g.batch['windows']]
        if mode == 'census_failure':
            raise guard.GuardError('injected census failure')
        return []
    tasks = ('old',) if mode in ('eof','deadline') else ('old', 'next', 'check')
    class _Deadline(_Turnover):
        def service(self):
            # Force a child deadline on a real still-pending ticket.
            if mode != 'deadline':
                super().service()
    before = {p.pid for p in active_children()}
    with patch.object(schedule, 'worker', _child), patch.object(schedule, 'GrantTransitions', _Deadline), \
         patch.object(guard._SocketSample, 'observe', census):
        _reject(lambda: g.request_open(os.getpid()))
        try:
            call = lambda: schedule.batch(arm, 17, tasks, root/f'{cycle}-{mode}', dict.fromkeys(tasks,'fixture'),g,config)
            if mode != 'turnover':
                try:
                    call()
                except (RuntimeError, EOFError, BrokenPipeError):
                    assert g.first_error
                else:
                    raise AssertionError('aborted worker batch accepted')
            else:
                result = call()
                assert set(result['jobs']) == set(tasks)
        finally:
            g.exit_census.set()
            if g.census:
                g.census.join(15)
                assert not g.census.is_alive()
    assert before == {p.pid for p in active_children()} and not g.batch['open']
    assert g.grant_fence.acquire(False)
    g.grant_fence.release()
    if mode == 'census_failure':
        assert len(g.census_errors) == 1 and g.first_error == 'injected census failure'
    elif mode == 'turnover':
        assert not g.census_errors and not g.batch['open']
        windows = g.batch['windows']
        assert len(windows) == 4 and len({w['pid'] for w in windows}) == 3
        assert [w['grant_id'] for w in windows] == list(range(1, 5))
        assert all(w['connected']['ack_ns'] <= w['request_start_ns'] <= w['transport_end_ns'] <=
                   w['release_requested_ns'] <= w['close_ns'] for w in windows)
        deferred = g.batch['grant_deferrals']
        assert len([d for d in deferred if d['action'] == 'release']) == 1
        if arm == 'D':
            assert sum(d['action']=='open' for d in deferred) == 2


def _slots():
    b = dict(max_processing_slots=0,slot_proof=None,windows=[
        dict(pid=10+i, grant_id=i+1, request_start_ns=10+i, transport_end_ns=20-i) for i in range(3)])
    def witness(a,z):
        b['slot_candidates'] = [dict(start_ns=a, end_ns=z, processing_ids=[0,1,2], covering_worker_pids=[10,11,12])]
        guard.Campaign._final_slots(b)
    witness(3,4); witness(19,20); witness(20,21)
    assert b['slot_proof'] is None
    witness(13,14)
    assert b['slot_proof']['covering_grant_ids'] == [1,2,3]


def _reuse_fd(pipe, port):
    try:
        grant = pipe.recv()
        with socket.create_connection(('127.0.0.1', port)) as original, socket.socket() as replacement:
            leg = grants.socket_leg(original, port)
            packet = (grant, *leg, time.monotonic_ns())
            os.dup2(replacement.fileno(), original.fileno())
            pipe.send(packet)
            assert pipe.recv() == 'exit'
    finally:
        pipe.close()


def _real_fd_reuse(root, port):
    ctx = schedule.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_reuse_fd, args=(child, port))
    g = guard.Campaign(root, initial_preset=guard.IQ, allow_switch=False)
    g.batch = dict(arm='C', windows=[], open={})
    process.start()
    child.close()
    try:
        _reject(lambda: g.request_open(process.pid))
        g.observe_worker(process.pid)
        parent.send(g.request_open(process.pid))
        assert parent.poll(5)
        packet = parent.recv()
        _reject(lambda: g.worker_connected(process.pid, packet, expected_port=port))
        parent.send('exit')
        process.join(5)
        assert process.exitcode == 0
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
        process.join(5)


def self_check():
    _slots()
    with tempfile.TemporaryDirectory() as tmp, _Server(('127.0.0.1',0), _Peer) as server:
        server.peer_closed = threading.Event()
        root = Path(tmp)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            _real_fd_reuse(root, server.server_port)
            for cycle in range(100):
                _cycle(root, ('C','D')[cycle%2], server, cycle)
            for mode in ('eof','deadline','census_failure'):
                _cycle(root, 'D', server, 100, mode)
        finally:
            server.shutdown()
            thread.join(5)
            assert not thread.is_alive()
