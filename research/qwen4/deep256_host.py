"""One exclusive GPU handoff. No installation, system tuning or process-name kills."""
from contextlib import contextmanager, closing
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess as sp
import sys
import threading
import time

R = Path(__file__).resolve().parent
APP = Path.home() / 'app/infer-server'
SRC = R.parents[1] / 'scripts'
D = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
S = D.parent / 'strata'
MODEL = 'qwen4-strata-256k'
ALIAS = 'qwen4-256k'
TRIAL_ENV = ('QWEN4_TRIAL_ARM', 'QWEN4_STRATA_ARM')
sys.path[:0] = [str(R), str(SRC)]
import coding_cpu_guard as guard
import deep256_agent_clients
import handoff_resources as hr
import picker_local_native as native
import picker_paging
sys.path.insert(0, str(D))
import coord
sys.path.pop(0)
sys.path.insert(0, str(guard.BASE / 'picker-iq3-v1'))
from deploy import OLD, module
rt = module()
for mod, parent in ((guard,SRC), (native,SRC), (hr,SRC), (picker_paging,SRC), (coord,D), (rt,APP/'scripts')):
    if Path(mod.__file__).resolve().parent != parent:
        raise ImportError(mod.__name__)
sys.path.insert(0, str(R))
now = time.monotonic
cancelled = threading.Event()


class Blocked(RuntimeError):
    pass


def need(ok, reason):
    if not ok:
        raise Blocked(reason)


def save(path, data):
    # Reject invalid JSON before publishing an exclusive, immutable receipt.
    text = json.dumps(data, sort_keys=True, allow_nan=False, default=str)
    with path.open('x') as out:
        out.write(text)
        out.write('\n')
    path.chmod(0o400)


def append(path, **data):
    with path.open('a') as out:
        out.write(json.dumps(dict(at=time.time(), **data), allow_nan=False, default=str)+'\n')


def record(run, event, **data):
    append(run/'ledger.jsonl', event=event, **data)
    print(time.strftime('%H:%M:%S'), event, data.get('arm',''), data.get('reason',''), flush=True)


def request(port, route, key=None, *, body=None, expected=200, timeout=6):
    with closing(http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)) as conn:
        headers = {'Content-Type':'application/json'}
        if key:
            headers['Authorization'] = 'Bearer '+key
        conn.request('POST' if body else 'GET', route, json.dumps(body) if body else None, headers)
        with conn.getresponse() as resp:
            need(resp.status == expected, f'{port}{route}: HTTP {resp.status}')
            return json.load(resp) if expected == 200 else None


def live_key():
    return guard.load(guard.SC_CFG)['api_key']


def status():
    return request(8090, '/status', live_key(), timeout=12)


def selected(s):
    need(s['engine'] == 'local' and s['active_preset'] == s['preset'] == MODEL and s['active_alias'] == ALIAS
         and s['n_ctx'] == 262144 and s['slots'] == 1 and s['busy'] is False and not s['switch_error']
         and not s.get('switching_to'), 'wrong or busy picker')


def idle(rows):
    return (len(rows) == 1 and rows[0]['id'] == 0 and rows[0]['n_ctx'] == 262144
            and rows[0]['is_processing'] is False)


def check_api(key, *, profile=None):
    model, context = (profile.model, profile.context) if profile else (MODEL, 262144)
    h = request(8080, '/health')
    need(h['loaded'] is True and h['status'] == 'ok' and h['model'] == model and h['api_key'] is True
         and h['max_context'] == context, 'health or identity')
    request(8080, '/v1/models', expected=401)
    models = request(8080, '/v1/models', key)['data']
    need(len(models) == 1 and models[0]['id'] == model, 'backend identity')
    rows = request(8080, '/slots', key)
    need(not profile.slots(rows) if profile else idle(rows), 'wrong slot or in-flight request')


def check_clients(text, owned=None, *, profile=None):
    try:
        deep256_agent_clients.check(text, owned, profile=profile)
    except RuntimeError as exc:
        raise Blocked(str(exc)) from exc


def client_inventory():
    p = rt.command(['ss','-Hnt','state','connected','exclude','time-wait',
                    '( sport = :8080 or sport = :18080 or sport = :8090 )'], timeout=3)
    need(not p.stderr, 'socket query failed')
    return p.stdout


def clients(owned=None, *, profile=None):
    check_clients(client_inventory(), owned, profile=profile)


def drain_clients(deadline):
    # Cleanup only: a monitoring connection can outlive an aborted trial.
    # No new work is admitted and the caller must recheck ownership before release.
    while client_inventory().strip():
        need(now()<deadline, 'client did not drain before release')
        time.sleep(.25)


def _router_owner():
    unit = guard.units(guard.ROUTER)[guard.ROUTER]
    owner = guard.binding(unit)
    pid = int(unit['MainPID'])
    listeners = guard.sockets(listener=8090)
    need(unit['SubState']=='running' and pid>1 and guard.pidgroup(pid)==owner['group']
         and len(listeners)==1 and listeners[0].evidence=='reported'
         and [p for p,fd in listeners[0].owners]==[pid], 'unattributed picker listener')
    return owner


def _router_closed():
    need(not guard.sockets(listener=8090), 'unexpected picker listener during private trial')


@contextmanager
def _private_router(work, *, expected=None):
    # Discovery GETs can open sockets even with the exclusive switch lease.
    # Close the public listener, not the client guard. Never change enablement.
    hr.assert_switch_lease(rt,retained=True)
    owner = _router_owner()
    need(expected is None or owner == expected, 'picker generation changed before stop')
    save(work/'router-before.json',owner)
    clients()
    same_owner(rt.unit_info(guard.ROUTER),owner)
    try:
        rt.systemctl('stop',guard.ROUTER)
        need(rt.unit_info(guard.ROUTER)['ActiveState']=='inactive','picker failed to stop')
        _router_closed()
        save(work/'router-closed.json',dict(at=time.time()))
        yield
    finally:
        hr.assert_switch_lease(rt,retained=True)
        state = rt.unit_info(guard.ROUTER)
        if state['ActiveState']=='inactive':
            _router_closed()
            rt.systemctl('start',guard.ROUTER)
            deadline = now()+15
            while not guard.sockets(listener=8090):
                need(now()<deadline,'picker listener startup timeout')
                time.sleep(.1)
            resumed = _router_owner()
            need(resumed['invocation']!=owner['invocation'],'picker did not restart')
            save(work/'router-after.json',resumed)
        else:
            same_owner(state,owner)

def same_owner(unit, owner):
    need(unit.get('InvocationID') == owner['invocation'] and unit.get('ControlGroup') == owner['group']
         and unit.get('ActiveState') == 'active' and unit.get('SubState') == 'running', 'owner changed')
    need(guard.cgpath(owner['group']).stat().st_ino == owner['inode'], 'group replaced')


def floors(row, cg):
    need(row['gpu_free_mib'] >= 1536, 'VRAM below 1536 MiB')
    need(row['mem_available_bytes'] >= 8 << 30, 'host below 8 GiB')
    need(cg['status'] == 'observed' and cg['memory.swap.max'] == '0' and cg['memory.swap.current'] == 0,
         'swap or unobserved trial cgroup')
    need(not any(cg['memory.events'][k] for k in ('oom','oom_kill')), 'trial OOM')


def active(api):
    row = hr.collect(api, units=(api.LOCAL_UNIT,))
    inv = hr.local_owner(api, row)
    group = row['units'][api.LOCAL_UNIT]['ControlGroup']
    cg = row['groups'][group]
    need(not hr.violations(row, row, warmed=True), 'unsafe worker')
    floors(row,cg)
    return row, dict(unit=api.LOCAL_UNIT, invocation=inv, group=group, inode=cg['inode'], boot=row['boot_id'])


def control():
    need(not any(k in os.environ for k in TRIAL_ENV), 'clear trial overrides')
    native.preflight(MODEL)
    cfg = native._qwen4_strata_config(MODEL,'',R)
    del cfg['api_key'], cfg['log']
    return cfg


def attest(row, cfg, digest, *, profile=None):
    pid, = row['gpu_pids']
    proc = Path('/proc',str(pid))
    need((proc/'exe').resolve() == Path(cfg['exe']) and guard.sha(proc/'exe') == digest, 'engine drift')
    cmd = (proc/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    expected = [cfg['exe'],'--serve',*cfg['args']]
    if profile:
        need(cmd == profile.argv(cfg), 'private argument drift')
    else:
        need(cmd == expected or cmd == expected+['--conversation-cache-mib','11264'], 'effective argument drift')
    env = dict(x.split('=',1) for x in (proc/'environ').read_bytes().decode().rstrip('\0').split('\0'))
    safe = {**cfg['extra_env'], 'STRATA_START_RETRIES':'0','STRATA_NO_PRESET':'1','STRATA_KEEP_LEFTOVERS':'1',
            'CUDA_VISIBLE_DEVICES':'0','CUDA_DEVICE_ORDER':'PCI_BUS_ID'}
    if profile:
        safe.update(STRATA_ROUTE_TAIL_SKIP='0', STRATA_OFFLINE='1')
        need({k for k in env if k.startswith(('STRATA_', 'QWEN4_', 'CUDA_'))} == set(safe),
             'unexpected kernel or routing override')
    need(all(env.get(k)==v for k,v in safe.items()), 'effective environment drift')
    return dict(cmd=cmd,env=safe,sha256=digest,pid=pid)


def _selected_worker():
    need(rt.picker_authority(MODEL) == OLD, 'picker authority')
    selected(status())
    state = rt.selected_local_state()
    row, owner = active(rt)
    need(state['LOCAL_BOOT_ID'] == owner['boot'] and state['STRATA_PRESET'] == MODEL
         and state['LOCAL_INVOCATION'] == owner['invocation'], 'unbound picker generation')
    rt.local_idle(MODEL)
    check_api(live_key())
    return row, owner


def _drain_reconnects(pending):
    # Discovery can reconnect as soon as the router listens, before unlock.
    # Wait only for empty-queue router sockets. Never take ownership of them.
    hr.assert_switch_lease(rt, retained=True)
    deadline = now()+1
    router = _router_owner()
    while pending:
        if not all(re.fullmatch(r'ESTAB\s+0\s+0\s+\S+:8090\s+\S+:\d+', line.strip())
                   for line in pending.splitlines()):
            check_clients(pending)
        time.sleep(.05)
        pending = client_inventory()
        need(now() < deadline, 'router reconnect did not drain before return')
    need(_router_owner() == router, 'router replaced during return')


def admit(*, returning=False):
    row, owner = _selected_worker()
    pending = client_inventory()
    if returning and pending:
        _drain_reconnects(pending)
        row, current = _selected_worker()
        need(current == owner, 'worker replaced during return')
        pending = client_inventory()
    check_clients(pending)
    same_owner(rt.unit_info(rt.LOCAL_UNIT), owner)
    return row, owner


class TrialRuntime:
    def __init__(self):
        self.LOCAL_UNIT = 'deep256-'+secrets.token_hex(10)+'.service'

    def __getattr__(self, attr):
        return getattr(rt, attr)

    def unit_info(self, name):
        if name != self.LOCAL_UNIT:
            return rt.unit_info(name)
        result = rt.unit_info(name)
        if result.get('ActiveState') == 'active':
            result['Transient'] = guard.cmd('systemctl','--user','show',name,'-p','Transient','--value').strip()
        return result


def unowned(api):
    unit = api.unit_info(api.LOCAL_UNIT)
    need(unit.get('ActiveState') == 'inactive' and unit.get('LoadState') in ('loaded','not-found')
         and not unit.get('ControlGroup'), 'unresolved service')
    need(hr.inventory(rt) == ([], []), 'GPU or listener still present')


def release(api, owner, path):
    hr.assert_switch_lease(rt, retained=True)
    need(rt.boot_id() == owner['boot'], 'boot changed')
    clients()
    same_owner(api.unit_info(owner['unit']), owner)
    old = dict(boot_id=owner['boot'], invocations={owner['unit']:owner['invocation']}, observed=now())
    rt.systemctl('stop', owner['unit'])
    settle(api,owner,path,old['observed'])


def settle(api, owner, path, observed):
    old = dict(boot_id=owner['boot'], invocations={owner['unit']:owner['invocation']}, observed=observed)
    stopped = hr.stopped_unit_time(api, owner['unit'], old)
    append(path, stopped=stopped, owner=owner)
    count = 0
    until = now()+30
    base = rt.memory_sample()
    paging = pager(base)
    while now() < until:
        t = now()
        unit = api.unit_info(owner['unit'])
        need(unit.get('InvocationID','') in ('',owner['invocation']), 'new generation during release')
        group = hr.group_stat(owner['group'],owner['invocation'])
        drained = group['status'] == 'gone' or (group['status']=='observed' and group['inode']==owner['inode'] and not group['populated'])
        row = rt.memory_sample()
        ps = paging.observe(dict(row,boot=rt.boot_id()))
        need(not ps['violations'], 'paging at release')
        sockets,gpu = hr.inventory(rt)
        clean = (unit.get('ActiveState')=='inactive' and not unit.get('ControlGroup') and drained and not sockets
                 and not gpu and row['mem_available_bytes'] >= 52 << 30)
        count = hr.settle_count(count, clean)
        append(path, count=count, drained=drained, unit=unit, gpu=gpu, sockets=sockets, memory=row, paging=ps)
        if count == 10:
            unowned(api)
            return
        time.sleep(max(0,t+1-now()))
    raise Blocked('release barrier failed')


def pager(base):
    return picker_paging.Paging(os.sysconf('SC_PAGE_SIZE'), dict(base,boot=rt.boot_id()),max_gap_ns=3_000_000_000)


def proc_sample(pid):
    p = Path('/proc',str(pid))
    st = (p/'stat').read_bytes().rsplit(b') ',1)[1].split()
    rss = {k:int(v.split()[0]) for k,v in (s.split(':',1) for s in (p/'status').read_text().splitlines())
           if k in ('VmRSS','RssAnon','RssFile','VmPin','VmLck')}
    io = guard.nums(p/'io')
    threads = {}
    for sub in (p/'task').iterdir():
        try:
            threads[sub.name] = guard.procstat(f'{pid}/task/{sub.name}')[1]
        except (FileNotFoundError, ProcessLookupError):
            # A worker can retire before open (ENOENT) or during read (ESRCH).
            # Its CPU time remains in the process totals; never lose the leader.
            if sub.name == str(pid):
                raise
    need(str(pid) in threads and guard.procstat(pid)[0]==int(st[19]), 'process changed during CPU sampling')
    return dict(pid=pid,ticks=int(st[11])+int(st[12]),minor=int(st[7]),major=int(st[9]),rss_kib=rss,
                read=io['read_bytes:'],written=io['write_bytes:'],threads=threads)


class Monitor:
    def __init__(self, api, work, cfg, *, live=False, profile=None):
        need(not (live and profile), 'private profile on live monitor')
        self.profile_id = profile
        self.api, self.work, self.cfg, self.live = api,work,cfg,live
        self.owner = self.failure = self.port = None
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch)
        self.minimum, self.available, self.peak = 1<<30, 1<<60, 0
        self.log = work/'engine.log'
        self.offset = 0
        self.tail = b''
        self.base = rt.memory_sample()
        self.paging = pager(self.base)
        self.profile = (Path(cfg['args'][cfg['args'].index('--expert-profile')+1])
                        if '--expert-profile' in cfg['args'] else None)
        self.digest = guard.sha(self.profile) if self.profile else None
        self.expected_state = (APP/'.engine-state').read_bytes()
        self.listener = None

    def _inventory(self):
        # ss -p scans /proc before dumping sockets. A bind between those steps
        # can appear ownerless. Establish presence first, then require a full
        # ownership join and the same socket for the rest of the trial.
        if not self.live and self.listener is None:
            resp = rt.command(['ss','-Hlnt','( sport = :8080 or sport = :18080 )'],timeout=2)
            need(not resp.stderr.strip(),'incomplete listener inventory')
            if not resp.stdout.strip():
                gpu = rt.command(['nvidia-smi','--id=0','--query-compute-apps=pid',
                                  '--format=csv,noheader,nounits'],timeout=3)
                pids = [int(p) for p in gpu.stdout.splitlines()]
                need(not gpu.stderr.strip() and all(p>0 for p in pids),'incomplete compute inventory')
                return [],pids
        sockets,pids = hr.inventory(rt)
        need(len(sockets)==1 and sockets[0]['port']=='8080','missing or unexpected backend listener')
        need(self.listener is None or self.listener==sockets[0],'backend listener changed')
        self.listener = sockets[0]
        return sockets,pids

    def check(self):
        need(not cancelled.is_set(), 'campaign interrupted')
        if self.failure:
            raise self.failure

    def sample(self):
        row = rt.memory_sample()
        row['paging'] = self.paging.observe(dict(row,boot=rt.boot_id()))
        need(not row['paging']['violations'], 'paging: '+str(row['paging']['violations']))
        need((APP/'.engine-state').read_bytes()==self.expected_state and
             (not self.profile or guard.sha(self.profile)==self.digest), 'picker or profile drift')
        row['device'] = guard.cmd('nvidia-smi','--query-gpu=utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu',
                                  '--format=csv,noheader,nounits',timeout=2).strip()
        owner = self.owner
        sockets,pids = self._inventory()
        if owner:
            same_owner(self.api.unit_info(owner['unit']),owner)
            group = owner['group']
            cg = hr.group_stat(group,owner['invocation'],local_sandbox=True)
            row['cg'] = cg
            row['pids'] = pids
            need(all(guard.inside(guard.pidgroup(p),group) for p in pids+[s['pid'] for s in sockets]), 'foreign GPU or listener')
            row['cpu'] = [proc_sample(pid) for pid in pids]
            self.peak = max(self.peak,cg['memory.current'])
        self.minimum = min(self.minimum,row['gpu_free_mib'])
        self.available = min(self.available,row['mem_available_bytes'])
        append(self.work/'resources.jsonl', **{k:v for k,v in row.items() if k!='at'})
        if owner:
            floors(row,cg)
            if not self.live:
                _router_closed()
                with self.lock:
                    clients(self.port, profile=self.profile_id)
        if self.log.exists():
            with self.log.open('rb') as f:
                f.seek(self.offset)
                data = self.tail+f.read()
                self.offset = f.tell()
            self._observe_log(data)
            self.tail = data[-128:]

    def _observe_log(self, data):
        need(not guard.FLAGS.search(data), 'native fatal or recovery')

    def watch(self):
        try:
            while not self.done.is_set():
                start = now()
                self.sample()
                self.done.wait(max(0,start+.5-now()))
        except Exception as exc:
            self.failure = exc

    def stop(self):
        self.done.set()
        self.thread.join()
        save(self.work/'safety.json',dict(gpu_free_min_mib=self.minimum,mem_available_min=self.available,
             peak_cgroup_bytes=self.peak,paging_peak=self.paging.peak,error=type(self.failure).__name__ if self.failure else None))

    def chat(self, key, body):
        from deep256_panel import sse
        self.check()
        port = 8090 if self.live else 8080
        payload = json.dumps(dict(body,model=ALIAS if self.live else MODEL,stream=True,stream_options={'include_usage':True})).encode()
        timeout = 600 if len(payload)>90000 or body['max_tokens']>4096 else 120
        with closing(http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)) as conn:
            with self.lock:
                clients()
                conn.connect()
                self.port = conn.sock.getsockname()[1]
            try:
                start = now()
                conn.request('POST','/v1/chat/completions',payload,{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
                with conn.getresponse() as resp:
                    need(resp.status==200, f'chat HTTP {resp.status}')
                    result = sse(resp,start)
                need(now()-start <= timeout,'request over deadline')
                self.check()
                return result
            finally:
                with self.lock:
                    conn.close()
                    self.port = None


def await_idle(key, deadline, *, profile=None):
    while now()<deadline:
        rows = request(8080,'/slots',key)
        drained = not profile.slots(rows) if profile else idle(rows)
        if drained:
            drain_clients(min(now()+30,deadline))
            return
        time.sleep(.5)
    raise Blocked('worker failed to drain')


def launch_args(api, cfg, work, private, *, campaign=False):
    env = dict(HOME=str(work),PATH='/usr/bin:/bin',CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',
               HF_HUB_OFFLINE='1',PYTHONPATH=cfg['cwd'],PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
               STRATA_NO_PRESET='1',STRATA_START_RETRIES='0',STRATA_KEEP_LEFTOVERS='1',LD_LIBRARY_PATH=':'.join(cfg['lib_dirs']))
    if campaign:
        env['INFER_DATA_DIR'] = str(D.parent.parent)
    properties = ['Type=exec','KillMode=control-group','MemoryMax=53G','MemorySwapMax=0','TasksMax=512',
                  'LimitCORE=0','UMask=0077','Restart=no','StandardOutput=null','StandardError=null','TimeoutStopSec=infinity']
    return ['systemd-run','--user','--quiet','--collect','--unit='+api.LOCAL_UNIT,'--working-directory='+str(work),
            *['--property='+p for p in properties],'/usr/bin/env','-i',*[k+'='+v for k,v in env.items()],
            native._PYTHON,'-B',APP/'scripts/picker_local_native.py',private]


def wait_loaded(api, monitor, key, deadline):
    while now()<deadline:
        monitor.check()
        if api.unit_info(api.LOCAL_UNIT).get('ActiveState')!='active':
            raise Blocked('trial exited at startup')
        try:
            with monitor.lock:
                h = request(8080,'/health',timeout=3)
        except (ConnectionRefusedError,ConnectionResetError,TimeoutError):
            pass
        else:
            if h.get('loaded'):
                with monitor.lock:
                    check_api(key, profile=monitor.profile_id)
                return
        # A half-second tick alone exceeds the 3% startup gate on a 14s load.
        time.sleep(.05)
    raise Blocked('startup timeout')


@contextmanager
def private_trial(work, cfg, binary_hash, *, campaign=None):
    api = TrialRuntime()
    _router_closed()
    unowned(rt)
    clients()
    hr.assert_switch_lease(rt,retained=True)
    key = secrets.token_urlsafe(32)
    private = work/'private.json'
    mon = campaign.monitor(api, work, cfg) if campaign else Monitor(api,work,cfg)
    cmd = launch_args(api, cfg, work, private, campaign=campaign is not None)
    if campaign:
        need(api.unit_info(api.LOCAL_UNIT)['LoadState'] == 'not-found', 'trial unit collision')
    mon.thread.start()
    started = now()
    loaded = created = False
    try:
        with private.open('x') as out:
            created = True
            json.dump(dict(cfg, api_key=key, log=str(work/'engine.log')),out)
        if campaign:
            campaign.begin_unit(api.LOCAL_UNIT)
        sp.run(cmd, check=True, timeout=min(30, mon.budget()) if campaign else 30)
        owner = dict(guard.binding(guard.units(api.LOCAL_UNIT)[api.LOCAL_UNIT]),boot=rt.boot_id())
        mon.owner = owner
        save(work/'owner.json',owner)
        if campaign:
            mon.sample_worker(owner, 'bind')
        wait_loaded(api,mon,key,min(started+30, mon.deadline) if campaign else started+360)
        loaded = True
        private.unlink()
        row, actual = active(api)
        need(owner==actual,'trial generation changed')
        save(work/'effective.json',attest(row,cfg,binary_hash,profile=mon.profile_id))
        startup = now()-started
        yield mon,key,startup
        mon.check()
        row, actual = active(api)
        need(owner==actual,'lost trial')
        save(work/'end.json',attest(row,cfg,binary_hash,profile=mon.profile_id))
    finally:
        try:
            if created:
                private.unlink(missing_ok=True)
        finally:
            if campaign:
                mon.drain(key, loaded, started, cmd[-4:])
            else:
                mon.stop()
        if not campaign and mon.owner:
            if loaded:
                await_idle(key, now()+600)
            if api.unit_info(api.LOCAL_UNIT).get('ActiveState') == 'active':
                release(api,mon.owner,work/'release.jsonl')
            else:
                unowned(api)
                settle(api,mon.owner,work/'release.jsonl',started)
    mon.check()


def switch(leased):
    env = {k:v for k,v in os.environ.items() if k not in (*TRIAL_ENV,'PYTHONPATH')}
    if leased:
        env['PICKER_SELECTION_NS'] = str(time.monotonic_ns())
    sp.run([APP/'scripts/switch-engine.sh',*(['--switch-lease'] if leased else []),'local',MODEL],
           check=True,env=env,timeout=600)


def restore(previous):
    hr.assert_switch_lease(rt,retained=True)
    drain_clients(now()+30)
    need(rt.picker_authority(MODEL)==OLD and rt.selected_local_state()==previous, 'refusing restoration over drift')
    unowned(rt)
    clients()
    switch(True)
    _, owner = active(rt)
    need(owner['invocation']!=previous['LOCAL_INVOCATION'], 'return invocation unchanged')
    check_api(live_key())
    return owner


@contextmanager
def window(run, work, *, campaign=None):
    with guard.locks(shared_switch=False):
        if campaign:
            campaign.lane.check(idle=True)
        else:
            need(coord.get_gpu_state()=='idle','GPU lane claimed')
        row, owner = admit()
        previous = rt.selected_local_state()
        hr.outgoing(rt,work,baseline=row,retained_root=OLD)
        need(previous==rt.selected_local_state(), 'selection changed')
        save(work/'before.json',owner)
        if campaign:
            campaign.claim(row, owner)
        else:
            coord.set_gpu_state('running',MODEL,run.name,'deep256')
        released = False
        result = owner
        try:
            with _private_router(work, expected=campaign.plan.get('router') if campaign else None):
                try:
                    if campaign:
                        campaign.before_stop(owner, previous)
                    observed = now()
                    try:
                        release(rt,owner,work/'release.jsonl')
                    except BaseException:
                        if campaign:
                            released = campaign.drained(owner, previous, observed)
                        raise
                    released = True
                    yield
                finally:
                    if released:
                        if campaign:
                            campaign.before_restore()
                        result = restore(previous)
        finally:
            try:
                row, actual = admit(returning=released and result != owner)
                need(actual==result,'picker did not return to expected generation')
                if campaign:
                    campaign.returned(row, actual)
                if released:
                    save(work/'restored.json',result)
                    record(run,'restored',owner=result)
            except BaseException as exc:
                record(run,'return-blocked',reason=str(exc))
                if campaign:
                    campaign.lane.transition('blocked')
                else:
                    coord.set_gpu_state('blocked',MODEL,run.name,'deep256')
                raise
            else:
                if campaign:
                    campaign.lane.transition('idle')
                    # Keep the original exclusive lease until the last stock check
                    # and receipt. A new request may take a shared lease on unlock.
                    campaign.verify_return()
                else:
                    coord.set_gpu_state('idle',MODEL,owner='deep256')
    if not campaign:
        selected(status())
