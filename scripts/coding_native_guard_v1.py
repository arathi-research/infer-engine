"""Read-only native endpoint observer for the standalone opt-in workflow. Never starts/stops an engine."""
import hashlib
import os
from pathlib import Path
import signal
import stat
import subprocess
import threading
import time
import urllib.parse
import urllib.request

from coding_policy_v1 import ev


def require(ok, message):
    if not ok:
        raise ev.EvaluationError('resource_guard',message)


def frozen_pid(pid):
    raw = (pid/'stat').read_text()
    return (pid.name, raw[raw.rindex(')')+2:].split()[19])


def listener(port):
    sockets = set()
    for net in ('tcp','tcp6'):
        for line in Path('/proc/net',net).read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3]=='0A' and int(fields[1].split(':')[-1],16)==port:
                sockets.add('socket:['+fields[9]+']')
    pids = []
    for pid in Path('/proc').glob('[0-9]*'):
        try:
            if pid.stat().st_uid!=os.getuid():
                continue
            argv = (pid/'cmdline').read_bytes().decode().split('\0')
            if 'serve.server' not in argv or '--config' not in argv:
                continue
            if any(os.readlink(fd) in sockets for fd in (pid/'fd').iterdir()):
                pids.append((pid,Path(argv[argv.index('--config')+1]).resolve(strict=True)))
        except (FileNotFoundError,ProcessLookupError,PermissionError,UnicodeError):
            continue
    require(len(pids)==1,'cannot identify exactly one owned native listener')
    return pids[0]


def nvidia(query):
    proc = subprocess.run(['nvidia-smi','--id=0',query,'--format=csv,noheader,nounits'],stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=3,check=True,text=True)
    return [x.strip() for x in proc.stdout.splitlines() if x.strip()]


def group(pid):
    parts = [x.split(':',2)[2] for x in (pid/'cgroup').read_text().splitlines() if x.startswith('0::/')]
    require(len(parts)==1,'missing unified runtime cgroup')
    return Path('/sys/fs/cgroup')/parts[0].lstrip('/')


class Observer:
    def __init__(self,client,directory):
        self.client,self.directory=client,directory
        base=urllib.parse.urlsplit(client.base)
        self.origin=urllib.parse.urlunsplit((base.scheme,base.netloc,'','',''))
        self.server,self.config=listener(base.port or (80 if base.scheme=='http' else 443))
        self.config_hash=hashlib.sha256(self.config.read_bytes()).hexdigest()
        config=ev.strict_json(self.config.read_text())
        require(config['model_name']==client.model and not config.get('reasoning_close_retry',False) and
                not config.get('reasoning_loop_recovery',False),'model mismatch or recovery enabled')
        self.server_identity=frozen_pid(self.server)
        logs=[Path(config['log']).resolve(strict=True)]
        for name in ('1','2'):
            log=(self.server/'fd'/name).resolve(strict=True)
            require(stat.S_ISREG(log.stat().st_mode),'native server stdout/stderr not observable')
            if log not in logs:
                logs.append(log)
        os.environ['QUALITY_LOG_PATHS']=ev.encode([str(p) for p in logs]).decode()
        self.logs=ev.LogWindow()
        gpus=nvidia('--query-compute-apps=pid')
        require(len(gpus)==1 and gpus[0].isdigit(),'need one identifiable GPU worker on GPU 0')
        self.gpu=Path('/proc')/gpus[0]
        self.gpu_identity=frozen_pid(self.gpu)
        proc=self.gpu
        while proc.name not in ('0','1') and proc!=self.server:
            raw=(proc/'stat').read_text()
            proc=Path('/proc')/raw[raw.rindex(')')+2:].split()[1]
        require(proc==self.server,'GPU worker not owned by native listener')
        self.groups={group(self.server),group(self.gpu)}
        self.group_ids={str(p):p.stat().st_ino for p in self.groups}
        self.baseline_oom=self.oom()
        self.base_vm=self.vm()
        self.health()
        self.last_ids=set(); self.last_count=None;self.last_sample=None
        self.samples=(directory/'resources.jsonl').open('xb',buffering=0)
        metadata={'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'server':self.server_identity,
                  'gpu':self.gpu_identity,'cgroup_inodes':self.group_ids,'logs':[str(p) for p in logs],
                  'model':client.model,'endpoint':client.base,'runtime_config_sha256':self.config_hash,
                  'runtime_answer_room':config.get('answer_room','server default'),'runtime_reasoning_budget_tokens':config.get('reasoning_budget_tokens','server default'),
                  'comparison_budget_equivalence_established':False,'initial_vmstat':self.base_vm}
        ev.private_write(directory/'binding.json',metadata)
        self.stop_event=threading.Event();self.error=None
        self.thread=threading.Thread(target=self.watch,name='local-workflow-guard',daemon=True)

    def get(self,route):
        req=urllib.request.Request(self.origin+route,headers={'Authorization':'Bearer '+self.client.key})
        with self.client.opener.open(req,timeout=3) as response:
            data=response.read(16*1024**2+1)
            require(len(data)<=16*1024**2,'telemetry oversized')
            return ev.strict_json(data)

    def health(self):
        ready=self.get('/health'); slots=self.get('/slots')
        require(ready.get('status')=='ok' and ready.get('model')==self.client.model and ready.get('max_context')==131072 and
                isinstance(slots,list) and slots and all(s.get('n_ctx')==131072 for s in slots),'failed authenticated ready/slot context')
        work=self.get('/v1/telemetry')['work']
        require(all(s.get('is_processing') is False for s in slots) and work.get('admission_reserved')==0 and work.get('requests')==[],
                'noncampaign work active or unobservable; leave endpoint alone')
        ev.private_write(self.directory/'readiness.json',{'model':ready['model'],'images':ready.get('images'),'slots':[s['n_ctx'] for s in slots],
                                                          'authentication_enabled':ready.get('api_key') is True,'at_monotonic':time.monotonic()})

    def oom(self):
        result={}
        for p in self.groups:
            v=dict(x.split() for x in (p/'memory.events').read_text().splitlines())
            result[str(p)]={k:int(v[k]) for k in ('oom','oom_kill')}
        return result

    @staticmethod
    def vm():
        vm=dict(x.split() for x in Path('/proc/vmstat').read_text().splitlines())
        return {k:int(vm[k]) for k in ('pswpin','pswpout','oom_kill')}

    def sample(self):
        row={'monotonic':time.monotonic(),**self.vm()}
        memory=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
        row.update(mem_available_bytes=int(memory['MemAvailable'].split()[0])*1024,gpu_free_mib=int(nvidia('--query-gpu=memory.free')[0]),oom=self.oom())
        require(frozen_pid(self.server)==self.server_identity and frozen_pid(self.gpu)==self.gpu_identity and
                all(p.stat().st_ino==self.group_ids[str(p)] for p in self.groups),'runtime identity changed')
        m=self.get('/metrics?requests=all'); total=m['totals']['requests']; engine=m['engine']; history=m['requests']
        require(engine['model']==self.client.model and engine['max_context']==131072 and type(total) is int and isinstance(history,list),'telemetry identity or count mismatch')
        ids=[r['id'] for r in history]
        require(len(ids)==len(set(ids)) and all(isinstance(i,str) and i for i in ids),'unidentifiable completed requests')
        new=[] if self.last_count is None else [r for r in history if r['id'] not in self.last_ids]
        require(self.last_count is None or len(new)==total-self.last_count,'missing/reset metrics history')
        row.update(completed=total,expert_reads=[{'request_id':r['id'],'count':r['file_blobs'],'mb':r['file_mb']} for r in new])
        self.samples.write(ev.encode(row)+b'\n')
        require(self.last_sample is None or 0<row['monotonic']-self.last_sample<=3,'resource sampling gap')
        require(all(row[k]==self.base_vm[k] for k in ('pswpout','oom_kill')) and row['mem_available_bytes']>=8*1024**3
                and row['gpu_free_mib']>=512 and row['oom']==self.baseline_oom,'memory, swap or OOM guard failed')
        require(all(type(r['count']) is int and r['count']==0 and type(r['mb']) in (float,int) and r['mb']==0 for r in row['expert_reads']),'warmed expert reads or missing counters')
        self.last_count,self.last_ids,self.last_sample=total,set(ids),row['monotonic']

    def watch(self):
        try:
            while not self.stop_event.wait(1):
                self.sample()
        except Exception as exc:
            self.error=exc
            if not self.stop_event.is_set():
                os.kill(os.getpid(),signal.SIGUSR1)

    def checkpoint(self,*_):
        if self.error:
            raise ev.EvaluationError('resource_guard','observer failed: '+str(self.error)) from self.error
        require(self.last_sample is not None and 0<=time.monotonic()-self.last_sample<=3,'no fresh observer sample')

    def __enter__(self):
        self.sample(); self.base_count=self.last_count
        self.previous=signal.signal(signal.SIGUSR1,self.checkpoint)
        self.thread.start()
        return self

    def __exit__(self,kind,exc,tb):
        self.stop_event.set()
        try:
            self.thread.join(10)
            require(not self.thread.is_alive(),'observer did not stop')
            self.checkpoint(); self.sample()
            log=self.logs.finish()
            ev.private_write(self.directory/'log-window.json',log)
            require(log['verified'] and not log['invalidated'],'engine logs missing or recovery detected')
            self.health()
            require(self.config_hash==hashlib.sha256(self.config.read_bytes()).hexdigest() and
                    self.last_count-self.base_count==len(self.client.requests),'config changed, concurrent noncampaign request or missing request receipt')
        finally:
            signal.signal(signal.SIGUSR1,self.previous)
            self.samples.close()
