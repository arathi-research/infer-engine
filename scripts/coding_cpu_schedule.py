"""Process-isolated episodes; the parent owns all dispatch state and lease FDs."""
from collections import deque
from contextlib import contextmanager
from multiprocessing import get_context
from multiprocessing.connection import wait
import os
import resource
import signal
import time


class Tickets:
    def __init__(self, arm, jobs):
        self.limits = {'gpu': min(3, len(jobs)) if arm == 'D' else 1, 'adviser': 1, 'check': 2,
                       'episode': 1 if arm == 'A' else len(jobs)}
        self.queues = {k: deque() for k in self.limits}
        self.owners = {k: set() for k in self.limits}
        self.advice_order = deque(jobs)

    def enter(self, job, lane):
        q = self.queues[lane]
        if job in q or job in self.owners[lane]:
            raise RuntimeError('duplicate ticket')
        q.append(job)

    def grants(self):
        for lane, q in self.queues.items():
            active = self.owners[lane]
            while q and len(active) < self.limits[lane]:
                if lane == 'adviser':
                    if not self.advice_order or self.advice_order[0] not in q:
                        break
                    job = self.advice_order.popleft()
                    q.remove(job)
                else:
                    job = q.popleft()
                active.add(job)
                yield job, lane

    def leave(self, job, lane):
        self.owners[lane].remove(job)

    def cancel(self, job):
        for lane in self.limits:
            if job in self.queues[lane]:
                self.queues[lane].remove(job)
            self.owners[lane].discard(job)
        if job in self.advice_order:
            self.advice_order.remove(job)


def worker(pipe, args, key, helper, instrumented, context_job, campaign_token=None):
    import coding_cpu_episode as engine

    @contextmanager
    def gate(kind):
        pipe.send(('enter', kind))
        if pipe.recv() != kind:
            raise RuntimeError('invalid dispatch ticket')
        try:
            yield
        finally:
            pipe.send(('leave', kind))

    def interrupt(*_):
        raise KeyboardInterrupt('coordinator cancelled episode')

    signal.signal(signal.SIGTERM, interrupt)
    try:
        pipe.send(('ready', None))
        if pipe.recv() != 'episode':
            raise RuntimeError('episode not released')
        if instrumented:
            from coding_cpu_grant import WorkerGate
            gate = WorkerGate(pipe, time.monotonic()+engine.JOB_SECONDS)
            gate.campaign_token = campaign_token
        if context_job is not None:
            import coding_cpu_context_worker
            with engine.ev.deadline(600):
                result = coding_cpu_context_worker.run(engine, key, context_job, args[3], gate)
        else:
            result = engine.episode(*args, gate, key, helper)
        result['verdict_at'] = result.get('end', time.monotonic())
        result['worker_cpu_s'] = time.process_time()
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        result['worker_local_children_cpu_s'] = usage.ru_utime + usage.ru_stime
        pipe.send(('result', result))
    except Exception as ex:
        pipe.send(('error', f'{type(ex).__name__}: {ex}'))
    finally:
        pipe.close()


class GrantTransitions:
    """Pending publications and releases. Never block the multiplexing loop on the census."""
    def __init__(self, guard, tickets, processes, channels):
        self.guard, self.tickets, self.processes, self.channels = guard, tickets, processes, channels
        self.queue = deque()
        self.releasing = set()

    def add(self, action, job, value=None):
        if action == 'release':
            if job not in self.tickets.owners['gpu'] or job in self.releasing:
                raise RuntimeError('early or repeated GPU release')
            self.releasing.add(job)
        self.queue.append([action, job, value, None])

    def service(self):
        g = self.guard
        while self.queue:
            if not g.grant_fence.acquire(blocking=False):
                now = time.monotonic_ns()
                for item in self.queue:
                    if item[3] is None:
                        item[3] = now
                break
            action, job, value, deferred = self.queue.popleft()
            pid = self.processes[job].pid
            try:
                g.check()
                if deferred is not None:
                    g.deferred_transition(action, pid, deferred, time.monotonic_ns())
                if action == 'open':
                    message = ('gpu', g.request_open(pid))
                else:
                    g.request_close(pid, value)
                    self.tickets.leave(job, 'gpu')
                    self.releasing.remove(job)
                    message = ('released', value[0])
            finally:
                g.grant_fence.release()
            self.channels[job].send(message)


def batch(arm, seed, tasks, directory, tags, guard, helper=None, *, context_job=None):
    ctx = get_context('spawn')  # never inherit application locks, threads or sockets
    tickets = Tickets(arm, tasks)
    processes, by_conn, channels, released, results = {}, {}, {}, {}, {}
    ready = set()
    instrumented = guard.instrumented
    if context_job is not None and not (instrumented and arm == 'C' and seed == 17 and len(tasks) == 1 and not helper):
        raise ValueError('context check requires one fixed IQ3 worker')
    transitions = GrantTransitions(guard, tickets, processes, channels) if instrumented else None
    start = time.monotonic()
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        for job in tasks:
            parent, child = ctx.Pipe()
            args = (arm, seed, job, directory / job, tags[job])
            proc = ctx.Process(target=worker, args=(child, args, guard.key, helper, instrumented, context_job, guard.campaign_token),
                               name=f'{arm}-{job}')
            proc.start()
            child.close()
            processes[job] = proc
            by_conn[parent] = job
            channels[job] = parent
            guard.observe_worker(proc.pid)
        while len(results) < len(tasks):
            guard.check()
            now = time.monotonic()
            if len(ready) < len(tasks) and now - start > 30:
                raise RuntimeError('episode process readiness deadline')
            if any(now - at > (600 if context_job is not None else 605) for job, at in released.items() if job not in results):
                raise RuntimeError('episode worker missed wall deadline')
            for conn in wait(list(by_conn), timeout=.005 if transitions and transitions.queue else .1):
                job = by_conn[conn]
                verb, value = conn.recv()
                if verb == 'ready' and value is None and job not in ready:
                    ready.add(job)
                    if len(ready) == len(tasks):
                        for item in tasks:
                            tickets.enter(item, 'episode')
                elif job not in released:
                    raise RuntimeError('worker message before episode release')
                elif verb == 'enter' and value in ('adviser', 'gpu', 'check'):
                    if transitions and (value == 'adviser' or job in transitions.releasing or
                            any(job in q for q in tickets.queues.values()) or
                            any(job in v for k,v in tickets.owners.items() if k != 'episode')):
                        raise RuntimeError('unexpected or overlapping worker lane request')
                    tickets.enter(job, value)
                elif transitions and verb == 'connected':
                    if job in transitions.releasing or job not in tickets.owners['gpu']:
                        raise RuntimeError('worker connected outside active grant')
                    guard.worker_connected(processes[job].pid, value)
                    conn.send(('connected', value[0]))
                elif transitions and verb == 'release':
                    transitions.add('release', job, value)
                elif verb == 'leave' and value in ('gpu', 'adviser', 'check') and not (transitions and value == 'gpu'):
                    tickets.leave(job, value)
                    if value == 'gpu':
                        guard.request_close(processes[job].pid)
                elif verb == 'result':
                    if (any(job in owners for k, owners in tickets.owners.items() if k != 'episode') or
                            any(job in q for q in tickets.queues.values())):
                        raise RuntimeError('episode returned holding permits')
                    tickets.cancel(job)
                    results[job] = value
                    del by_conn[conn]
                    if value.get('safety_violation') or value.get('resource_violation') or value.get('infrastructure_invalid'):
                        raise RuntimeError(f"invalid episode {job}: {value.get('failure')}: {value.get('detail')}")
                else:
                    raise RuntimeError(f'{job}: unexpected worker message {verb!r}')
            if transitions and transitions.queue:
                transitions.service()  # close before redistributing tickets, even on an empty wait
            for job, lane in tickets.grants():
                if lane == 'gpu':
                    if transitions:
                        transitions.add('open', job)
                        continue
                    guard.request_open(processes[job].pid)
                if lane == 'episode':
                    released[job] = time.monotonic()
                channels[job].send(lane)
            if transitions:
                transitions.service()
        end = max(v['verdict_at'] for v in results.values())
        return {'jobs': results, 'start': start, 'end': end, 'warm_s': end-start}
    except BaseException as exc:
        if instrumented:
            from coding_cpu_guard import GuardError
            # No future prompt/selection on ambiguous IPC, expired or cancelled work.
            guard._fail(exc if isinstance(exc, GuardError) else GuardError('measured worker batch aborted: '+type(exc).__name__))
            stopped = time.monotonic_ns()
            for action, job, _, blocked in transitions.queue:
                if blocked is not None:
                    guard.deferred_transition('aborted_'+action, processes[job].pid, blocked, stopped)
        raise
    finally:
        # SIGTERM unwinds the trusted sandbox's finally before the worker exits.
        for conn in channels.values():
            conn.close()  # wake both ACK waits even when the guard failed inside a census
        for job, proc in processes.items():
            if job not in results and proc.is_alive():
                proc.terminate()
        try:
            forced = []
            for job, proc in processes.items():
                proc.join(22)
                if proc.is_alive():
                    proc.kill()
                    proc.join(5)
                    forced.append(job)
            if instrumented and guard.first_error:
                guard.retire_aborted_grants(p.pid for p in processes.values() if not p.is_alive())
            if forced:
                if instrumented:
                    from coding_cpu_guard import GuardError
                    guard._fail(GuardError('measured worker did not drain after termination'))
                raise RuntimeError(f'{forced}: graceful worker cleanup failed')
        finally:
            for job in tasks:
                tickets.cancel(job)
            if results:
                from pathlib import Path
                import json
                (Path(directory) / 'verdicts.json').write_text(json.dumps(results, indent=2)+'\n')


def self_check():
    jobs = tuple('wxyz')
    for arm in 'AB':
        t = Tickets(arm, jobs[:2])
        for j in jobs[:2]:
            t.enter(j, 'episode')
        assert list(t.grants()) == [(j,'episode') for j in jobs[:1 if arm == 'A' else 2]]
        t.enter('w','gpu'); assert list(t.grants()) == [('w','gpu')]
        t.leave('w','gpu'); t.enter('w','check'); assert list(t.grants()) == [('w','check')]
        if arm == 'B':
            t.enter('x','gpu'); assert list(t.grants()) == [('x','gpu')]
            assert t.owners['check'] == {'w'}
        else:
            assert list(t.queues['episode']) == ['x'] and 'x' not in t.owners['episode']
    t = Tickets('D', jobs)
    for j in jobs:
        t.enter(j,'gpu')
    assert list(t.grants()) == [(j,'gpu') for j in jobs[:3]]
    assert list(t.queues['gpu']) == ['z']
    t.cancel('z'); t.leave('x','gpu'); assert not list(t.grants())
    for j in jobs:
        t.cancel(j)
    assert not any(t.owners.values()) and not any(t.queues.values())
    t = Tickets('E',jobs[:2]); t.enter('x','adviser'); assert not list(t.grants())
    t.enter('w','adviser'); assert list(t.grants()) == [('w','adviser')]
    t.cancel('w'); assert list(t.grants()) == [('x','adviser')]
    from coding_cpu_ipc_check import self_check as ipc_self_check
    ipc_self_check()
