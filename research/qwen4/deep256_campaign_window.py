"""One exclusive, cancellable private Qwen window; no service installation."""
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import threading

import deep256_agent_qwen as qwen
from deep256_campaign_guard import (ENGINE, RESERVE, REVISION, HARD, ARENA, PROJECT, MATCHED, TRACE,
                                    NATIVE_CLI, NATIVE_PARITY, NATIVE_PREFILL, VERIFIER_TRACKS, Lane, clock, digest, limit)
from deep256_campaign_profile import Profile
import deep256_host as h
from deep256_host import guard, need, now, save
import deep256_nano_guard as safety
import deep256_panel as panel
import deep256_traces as traces
import gpu_data_root
from run_deep256_nano import drain, interrupt
from run_deep256_repairs import budget as check_budget


def operator():
    gpu_data_root.require_shared_data_root()
    for name in ('verify-sealed-sync', 'status'):
        subprocess.run([Path.home()/'dev/infer-deploy/bin'/name], timeout=20, check=True,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    h.selected(h.status())


def stock(plan, *, returning=False):
    h.hr.assert_switch_lease(h.rt, retained=True)
    row, owner = h.admit(returning=returning)
    h.attest(row, plan['cfg'], plan['binary'], profile=Profile.SOLO)
    return owner


class Monitor(h.Monitor):
    def __init__(self, api, work, cfg, window):
        super().__init__(api, work, cfg, profile=window.profile)
        self.window, self.deadline = window, window.deadline
        self.current = {}
        self.sent = set()
        self.changed = threading.Condition(self.lock)
        self.aborted = False
        self.admissions = None
        self.window.host.interrupt = self.abort

    def abort(self):
        with self.changed:
            self.aborted = True
            self.changed.notify_all()
            for sock in self.current.values():
                interrupt(sock)

    def budget(self):
        self.check()
        return self.window.budget()

    def sample_worker(self, owner, phase):
        cg = h.hr.group_stat(owner['group'], owner['invocation'], local_sandbox=True)
        h.append(self.work/'worker.jsonl', phase=phase, cg=cg, observed=now())
        safety.worker(cg, owner)

    def sample(self):
        super().sample()
        self.budget()
        self.window.lane.check()
        if self.owner:
            self.sample_worker(self.owner, 'tick')

    def watch(self):
        super().watch()
        if self.failure:
            self.window.unsafe = True
            self.abort()

    def drain(self, key, loaded, started, argv):
        # Never kill a running generation. An unprovable drain leaves the
        # window blocked; the retained lease still protects the predecessor.
        try:
            self.abort()
            if loaded:
                with self.lock:
                    h.await_idle(key, now()+30, profile=self.profile_id)
            if not drain(self, started, list(map(str, argv))):
                # Even a failed startup must finish the unbound ten-sample
                # settle inside drain() before the predecessor may return.
                self.window.unsafe = True
            if self.window.pending_unit is not None:
                self.window.end_unit(self.api.LOCAL_UNIT)
        except BaseException:
            self.window.unsafe = True
            raise
        finally:
            self.window.host.interrupt = None
            self.stop()

    def _observe_log(self, data):
        super()._observe_log(data)
        if self.admissions is None:
            return
        with self.changed:
            if self.admissions is None:
                return
            # The monitor supplies a trailing fragment for split lines.
            base = self.offset-len(data)
            for match in re.finditer(rb'(?m)^strata batch: slot ([0-9]+) takes [0-9]+ tokens ', data):
                slot = int(match[1])
                if base+match.start() >= self.admission_start and slot < self.profile_id.width:
                    self.admissions.add(slot)
            self.changed.notify_all()

    def _wait_admission(self):
        # GEN can read the entire solo prompt before Strata starts BGEN.
        # After N-1 fresh copies, the last slot can be reading concurrently.
        # This only schedules the GET; the native log never proves occupancy.
        self.admission_start = self.log.stat().st_size
        self.admissions = set()
        try:
            def ready():
                return (self.aborted or self.sent != self.port or len(self.sent) != self.profile_id.width
                        or len(self.admissions) >= self.profile_id.width-1)

            observed = self.changed.wait_for(ready, min(5, self.budget()))
            self.budget()
            need(not self.aborted, 'cancelled diagnostic')
            panel.need(observed and self.sent == self.port and len(self.sent) == self.profile_id.width
                       and len(self.admissions) >= self.profile_id.width-1, 'missed native slot admission')
        finally:
            self.admissions = None

    def slots(self, key, *, wait_busy=False):
        # One authenticated observation, not repeated polling until a lucky hit.
        profile = self.profile_id

        def inventory():
            if not wait_busy:
                h.clients(self.port, profile=profile)
                return
            text = h.client_inventory()
            h.check_clients(text, self.port, profile=profile)
            need(len(text.splitlines()) == profile.width, 'missing diagnostic connection')

        with self.changed:
            if wait_busy:
                def sent():
                    return self.aborted or len(self.sent) == profile.width

                need(profile.width > 1 and self.changed.wait_for(sent, min(5, self.budget()))
                     and not self.aborted, 'incomplete diagnostic sends')
                self._wait_admission()
            inventory()
            start = now()
            try:
                rows = h.request(8080, '/slots', key, timeout=min(2, self.budget()))
                end = now()
            finally:
                inventory()
        profile.slots(rows)
        return start, end, rows

    def chat(self, key, body, *, deadline=None):
        profile = self.profile_id
        end = now() + min(self.budget(), 120)
        if deadline is not None:
            end = min(end, deadline)
        data = json.dumps(dict(body, model=profile.model, stream=True,
                               stream_options={'include_usage': True}), allow_nan=False).encode()
        with closing(http.client.HTTPConnection('127.0.0.1', 8080, timeout=min(3, self.budget()))) as conn:
            with self.lock:
                need(not self.aborted and len(self.current) < profile.width, 'cancelled or full campaign worker')
                h.clients(self.port, profile=profile)
                left = min(self.budget(), end-now())
                need(left > 0, 'connection deadline')
                conn.timeout = min(3, left)
                conn.connect()
                sock = conn.sock
                port = sock.getsockname()[1]
                need(port not in self.current, 'client source port collision')
                self.current[port] = sock
                self.port = frozenset(self.current)
            timer = threading.Timer(end-now(), interrupt, args=(sock,))
            try:
                self.budget()
                need(now() < end, 'connection deadline')
                timer.start()
                sock.settimeout(end-now())
                start = now()
                conn.request('POST', '/v1/chat/completions', data,
                             {'Authorization': 'Bearer '+key, 'Content-Type': 'application/json', 'Connection': 'close'})
                if profile.width > 1:
                    with self.changed:
                        need(not self.aborted, 'cancelled campaign send')
                        self.sent.add(port)
                        self.changed.notify_all()
                with conn.getresponse() as response:
                    result = panel.sse(response, start, profile=profile)
                received = now()
                self.budget()
                need(received <= end, 'stream over deadline')
                if profile.width > 1:
                    result['stream_lifetime'] = (start, received)
                return result
            finally:
                timer.cancel()
                with self.changed:
                    conn.close()
                    self.sent.discard(port)
                    del self.current[port]
                    self.port = frozenset(self.current) if self.current else None
                    self.changed.notify_all()


class Window:
    def __init__(self, run, plan, ledger):
        self.run, self.plan, self.ledger = run, plan, ledger
        self.work = run/'comparison'
        self.lane = Lane(h.coord, run, h.MODEL)
        self.profile = Profile[plan['profile']]
        self.unsafe = False
        self.restored = False
        self.pending_unit = None
        self.cap = limit(plan['track'])
        self.minimum = self.cap

    def budget(self, reserve=0):
        self.host.check()
        check_budget(self.deadline)
        remaining = min(self.deadline-now(), self.ends-clock()-RESERVE)
        self.minimum = min(self.minimum, remaining)
        need(remaining > 0, 'measurement deadline exhausted')
        # Refusing to start the next arm in time is not a host incident.
        panel.need(remaining > reserve, 'insufficient measured window')
        return remaining

    def claim(self, row, owner):
        need(owner == self.owner, 'generation changed before handoff')
        h.attest(row, self.plan['cfg'], self.plan['binary'], profile=Profile.SOLO)
        self.budget(self.plan['minimum_s'])
        self.lane.transition('claim')

    def before_stop(self, owner, previous):
        self.lane.check()
        self.budget()
        need(h.rt.selected_local_state() == previous and owner == self.owner, 'stock selection changed')
        h.same_owner(h.rt.unit_info(owner['unit']), owner)
        h.check_api(h.live_key())
        h.clients()

    def drained(self, owner, previous, observed):
        # stop may have succeeded before settle() failed. Never call stop a
        # second time or continue with the experiment on this path.
        self.unsafe = True
        h.hr.assert_switch_lease(h.rt, retained=True)
        self.lane.check()
        unit = h.rt.unit_info(owner['unit'])
        if unit.get('ActiveState') == 'active':
            h.same_owner(unit, owner)
            return False
        need(h.rt.boot_id() == owner['boot'] and h.rt.selected_local_state() == previous and
             h.rt.picker_authority(h.MODEL) == h.OLD, 'predecessor drift after stop')
        h.unowned(h.rt)
        h.clients()
        h.settle(h.rt, owner, self.work/'recovery-settle.jsonl', observed)
        return True

    def begin_unit(self, unit):
        need(self.pending_unit is None, 'previous trial not drained')
        self.pending_unit = unit

    def end_unit(self, unit):
        need(self.pending_unit == unit, 'unmatched trial release')
        self.pending_unit = None

    def before_restore(self):
        self.lane.check()
        need(self.pending_unit is None, 'cannot restore over an unverified trial drain')

    def returned(self, row, owner):
        self.lane.check()
        need(owner['boot'] == self.owner['boot'], 'return boot changed')
        h.attest(row, self.plan['cfg'], self.plan['binary'], profile=Profile.SOLO)

    def monitor(self, api, work, cfg):
        self.lane.check()
        self.budget()
        return Monitor(api, work, cfg, self)

    def arm(self, label, cfg, measure, validate):
        self.budget(self.plan['arm_s'])
        validate()
        binary = self.plan['binary']
        if self.plan['track'] == TRACE:
            import deep256_campaign_trace as trace
            binary = trace.arm_digest(self.plan, label, cfg)
        elif self.plan['track'] == ENGINE:
            import deep256_campaign_engine as engine
            binary = engine.arm_digest(self.plan, label, cfg)
        elif self.plan['track'] == REVISION:
            import deep256_campaign_revision as revision_panel
            binary = revision_panel.arm_digest(self.plan, label, cfg)
        elif self.plan['track'] == HARD:
            import deep256_campaign_hard as hard
            binary = hard.arm_digest(self.plan, label, cfg)
        elif self.plan['track'] == ARENA:
            import deep256_campaign_arena as arena
            binary = arena.arm_digest(self.plan, label, cfg)
        elif self.plan['track'] == PROJECT:
            import deep256_campaign_project as project
            binary = project.arm_digest(self.plan, label, cfg)
        elif self.plan['track'] == MATCHED:
            import deep256_campaign_matched as matched
            binary = matched.arm_digest(self.plan, label, cfg)
        elif self.plan['track'] in VERIFIER_TRACKS:
            from deep256_campaign_verifier import STUDIES
            binary = STUDIES[self.plan['track']].arm_digest(self.plan, label, cfg)
        self.lane.transition('arm', self.profile.model)
        arm = self.work/label
        arm.mkdir()
        save(arm/'config.json', cfg)
        with h.private_trial(arm, cfg, binary, campaign=self) as (mon, key, startup):
            def chat(body, *, check=None, deadline=None):
                if threading.current_thread() is not threading.main_thread():
                    need(check is None, 'main-thread stream guard used from worker')
                    return mon.chat(key, body, deadline=deadline)

                def remaining():
                    left = mon.budget()
                    if check is not None:
                        left = min(left, check())
                    if deadline is not None:
                        left = min(left, deadline-now())
                    panel.need(left > 0, 'request consumed reserved time')
                    return left

                return qwen._stream(mon, key, body, remaining)

            def emit(row):
                need(threading.current_thread() is threading.main_thread(), 'non-owner evidence write')
                path = arm/'cases.jsonl'
                h.append(path, **row)
                if row.get('event') == 'failure_roster':
                    # Flush the writers and seal before generating any retry.
                    with path.open('rb') as records:
                        os.fsync(records.fileno())

            mon.sample_worker(mon.owner, 'ready')
            need(not self.profile.slots(mon.slots(key)[2]), 'busy before panel')
            def slots(*, wait_busy=False):
                return mon.slots(key, wait_busy=wait_busy)

            result = measure(chat, mon.budget, emit, slots, mon.abort)
            save(arm/'panel.json', result)
            need(not self.profile.slots(mon.slots(key)[2]), 'busy after panel')
            mon.sample_worker(mon.owner, 'panel_end')
        self.budget()
        effective = guard.load(arm/'effective.json')
        need(traces.released(arm) and guard.load(arm/'end.json') == effective
             and not (arm/'private.json').exists(), 'unverified worker release')
        qwen._workers(traces.rows(arm/'resources.jsonl'), mon.owner, effective['pid'])
        summary = guard.load(arm/'safety.json')
        need(not summary['error'] and summary['gpu_free_min_mib'] >= 1536 and
             summary['mem_available_min'] >= 8 << 30 and summary['peak_cgroup_bytes'] > 0, 'worker floors')
        save(arm/'result.json', dict(panel=digest(result), safety=summary, startup_s=startup,
                                     remaining_s=self.minimum, cases=h.guard.sha(arm/'cases.jsonl')))
        return result

    def verify_return(self):
        """Called inside the host window after the router and idle lane have returned."""
        self.lane.check(idle=True)
        path = self.work/'restored.json'
        restarted = path.exists()
        owner = stock(self.plan, returning=restarted)  # Retain both exclusive locks.
        if restarted:
            need(owner == guard.load(path) and owner['boot'] == self.owner['boot'] and
                 owner['invocation'] != self.owner['invocation'], 'unverified return')
        else:
            need(owner == self.owner, 'unverified predecessor')
        operator()
        save(self.work/'verified.json', dict(owner=owner, restarted=restarted, idle=True))
        self.restored = True

    def execute(self, compare):
        operator()
        with guard.locks(shared_switch=False):
            self.lane.check(idle=True)
            self.owner = stock(self.plan)
            if 'after_paging' in self.plan or 'predecessor' in self.plan:
                need(self.owner == self.plan['predecessor'], 'stock generation changed between windows')
        trace = None
        if self.plan['track'] in (NATIVE_CLI, NATIVE_PARITY, NATIVE_PREFILL):
            from native_paging import Trace
            trace = Trace()
        self.host = safety.Host(h.pager, h.rt.boot_id, trace=trace)
        need(self.owner['boot'] == self.host.paging.base['boot'] == self.ledger.boot, 'boot changed')
        self.work.mkdir()
        self.host.thread.start()
        complete = False
        reservation = None
        try:
            self.host.check()
            reservation = self.ledger.reserve(self.plan['issue'], self.plan['track'], digest(self.plan))
            self.ends = reservation['at']+self.cap
            self.deadline = now() + (self.ends-clock()) - RESERVE
            with h.window(self.run, self.work, campaign=self):
                result = compare(self)
                self.budget()
            need(self.restored, 'missing verified stock return')
            complete = True
        except panel.Invalid:
            # A wrong answer, failed admission or contaminated measurement
            # is local to this bracket. Recovery and host checks still veto it.
            raise
        except BaseException:
            self.unsafe = True
            raise
        finally:
            paging = self.host.finish()
            save(self.work/'paging.json', paging)
            if reservation:
                unsafe = (self.unsafe or paging['violations'] or not self.restored
                          or self.pending_unit is not None or paging['swap_out_pages'] != 0)
                usable = complete and not paging['warning']
                outcome = 'unsafe' if unsafe else 'completed' if usable else 'rejected'
                self.ledger.finish(self.restored, outcome)
            if trace is not None and not paging['violations']:
                save(self.work/'native-paging.json', trace.report(paging))
        need(not paging['violations'], 'host paging violation')
        # Include warnings first seen in the final observer sample. Never
        # expose a decision for a bracket contaminated outside the arm.
        panel.need(not paging['warning'], 'host paging contaminated the measurement')
        return result
