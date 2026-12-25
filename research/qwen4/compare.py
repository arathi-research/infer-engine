"""One placement/worker/microbatch/draft comparison under the campaign lease. Always return to the incoming arm."""
import fcntl, json, os, re, statistics, subprocess, sys, time
from pathlib import Path
from gpu_data_root import require_shared_data_root
from coord import set_gpu_state
from seal import APP, base, idle, model
here=Path(__file__).resolve().parent
unit='picker-local.service'; switch=APP/'scripts/switch-engine.sh'; group=Path('/sys/fs/cgroup')/subprocess.check_output(['systemctl','--user','show',unit,'-p','ControlGroup','--value'],text=True).strip().lstrip('/')
def live():
    p=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','--value'],text=True).strip(); a=Path('/proc',p,'cmdline').read_bytes().decode().strip('\0').split('\0'); assert Path(a[0]).name=='llama-server' and a[a.index('-a')+1]==model
    arg=lambda k:a[a.index(k)+1]; assert arg('-c')=='131072' and arg('-np')=='1'; spec=arg('--spec-type'); return f"e{arg('-ncmoe')}-t{arg('-t')}-u{arg('-ub')}"+('' if spec=='none' else '-d'+arg('--spec-draft-n-max'))
def select(arm,directory,check_idle=True):
    for attempt in range(3):
        if check_idle and attempt==0: idle()
        stamp=str(time.monotonic_ns()); env=dict(os.environ,QWEN4_TRIAL_ARM=arm,PICKER_SELECTION_NS=stamp)
        logf=directory/('switch-'+stamp+'.log')
        with logf.open('wb') as f:
            proc=subprocess.run(['flock','-xn','--close',APP/'.engine-state.switch.lock',switch,'--switch-lease','local',model],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=560)
        if proc.returncode==0:
            assert live()==arm, 'effective worker flags differ'
            return
        txt=logf.read_text(errors='replace')
        if attempt<2 and '"phase": "picker-monitor"' in txt and '"status": "incomplete_observation"' in txt:
            time.sleep(1.5)
            continue
        raise subprocess.CalledProcessError(proc.returncode, proc.args)
def sample():
    info=dict(v.split(':',1) for v in Path('/proc/meminfo').read_text().splitlines()); vm=dict(v.split() for v in Path('/proc/vmstat').read_text().splitlines()); st=dict(v.split() for v in (group/'memory.stat').read_text().splitlines()); gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=2).strip().split(','); return dict(t=time.time(),gpu_free_mib=int(gpu[0]),gpu_util_pct=int(gpu[1]),gpu_w=float(gpu[2]),mem_available_gib=int(info['MemAvailable'].split()[0])/1048576,anon_gib=int(st['anon'])/2**30,file_gib=int(st['file'])/2**30,swap_bytes=int((group/'memory.swap.current').read_text()),paging=[int(vm[k]) for k in ('pswpin','pswpout','oom_kill')])
def restore(arm,directory):
    status=subprocess.check_output(['systemctl','--user','show',unit,'-p','ActiveState','--value'],text=True).strip()
    if status=='active':
        try: current=live()
        except (ValueError,AssertionError,FileNotFoundError): current=None
        if current==arm:return
        # A failed uncommitted worker may have no listener; the retained switch checks
        # its sealed launch receipt and drains it. Never stop an unrelated worker.
        select(arm,directory,check_idle=current is not None)
    elif status in ('inactive','failed'):
        select(arm,directory,check_idle=False)
    else: raise RuntimeError('transitional worker not safe to replace: '+status)
def _check_foreign_8090(pid, seen_own):
    def snap():
        return subprocess.check_output(['ss','-Hntp','state','established','( sport = :8090 or dport = :8090 )'],text=True).splitlines()
    def ingest(lines):
        now=time.monotonic()
        for r in lines:
            cols=r.split()
            if cols[3].endswith(':8090') and f'pid={pid},' in r:
                seen_own[cols[2]]=now
        for k in [k for k,t in seen_own.items() if now-t>5.0]:
            del seen_own[k]
    ss=snap(); ingest(ss)
    other_clients={r.split()[2] for r in ss if r.split()[3].endswith(':8090') and f'pid={pid},' not in r}
    suspects=[r for r in ss if r.split()[2].endswith(':8090') and r.split()[3] not in seen_own]
    if not suspects:
        return
    # Immediately fail on any non-loopback peer or any peer owned by another local PID.
    for r in suspects:
        peer=r.split()[3]
        if not (peer.startswith('127.0.0.1:') or peer.startswith('[::1]:')) or peer in other_clients:
            raise AssertionError(f'foreign picker client: {peer}')
    # Loopback peer may be mid-handshake or mid-teardown in ss netlink dump; recheck after 50ms and re-ingest own sockets.
    time.sleep(0.05)
    ss2=snap(); ingest(ss2)
    other2={r.split()[2] for r in ss2 if r.split()[3].endswith(':8090') and f'pid={pid},' not in r}
    still=[r for r in ss2 if r.split()[2].endswith(':8090') and (r.split()[3] not in seen_own or r.split()[3] in other2)]
    assert not still, f'foreign picker client: {still[0].split()[3]}'
def guarded(cmd,directory,label,limit):
    initial=sample(); end=time.monotonic()+limit; rows=[]; seen_own={}
    with (directory/(label+'.log')).open('wb') as log, (directory/(label+'-resources.jsonl')).open('x') as out:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while True:
                x=sample(); rows.append(x);print(json.dumps(x),file=out,flush=True)
                assert x['mem_available_gib']>=8 and x['gpu_free_mib']>=1536 and x['swap_bytes']==0 and x['paging']==initial['paging'], 'memory or paging guard'
                # Reject outside clients, including simultaneous local clients. Python panel/needle use this PID; router listens on loopback/LAN.
                if label!='omp':
                    _check_foreign_8090(proc.pid, seen_own)
                if proc.poll() is not None: break
                assert time.monotonic()<end,'benchmark timeout'; time.sleep(.45)
            if proc.returncode: raise RuntimeError(f'{label} exit {proc.returncode}; see {directory}')
        finally:
            if proc.poll() is None:
                import signal
                os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10)
    return dict(gpu_free_min_mib=min(r['gpu_free_mib'] for r in rows),host_available_min_gib=min(r['mem_available_gib'] for r in rows),samples=len(rows))
def trial(directory,label,arm):
    idle(); assert live()==arm; path=directory/(label+'.json'); set_gpu_state('scoring', active_arm=arm, current_run_id=directory.name)
    try:
        mem=guarded([sys.executable,'-B',here/'panel.py',path],directory,label,120)
    finally:
        set_gpu_state('switching', active_arm=arm, current_run_id=directory.name)
    v=json.loads(path.read_text())['summary']; print(label,arm,json.dumps({k:v[k] for k in ('correct','decode_tps','ttft_s','prefill_4k_tps','prefill_4k_ttft_s')}),mem,flush=True);return dict(arm=arm,summary=v,memory=mem)
def main():
    c,b=sys.argv[1:]; os.umask(0o077); d=here/f'compare-{time.time_ns()}'; d.mkdir(); print('receipts',d,flush=True)
    require_shared_data_root()
    with (base/'.next128-gpu-campaign.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); idle(); original=live(); rows=[]; switched=False
        set_gpu_state('switching', active_arm=original, current_run_id=d.name)
        try:
            for i,(tag,arm) in enumerate([('A1',c),('B',b),('A2',c)]):
                if live()!=arm: switched=True; select(arm,d)
                rows.append(trial(d,tag,arm))
        finally:
            if switched: restore(original,d)
            set_gpu_state('idle', active_arm=live())
        left,cand,right=[r['summary'] for r in rows]; parity=all(row['correct'] for row in (left,cand,right)) and left['fingerprints']==cand['fingerprints']==right['fingerprints']; thresholds={}
        for k,sign in [('decode_tps',1),('ttft_s',-1),('prefill_4k_tps',1),('prefill_4k_ttft_s',-1)]:
            x,y,z=[s[k]**sign for s in (left,cand,right)];thresholds[k]={'worst_gain': y/max(x,z)-1,'secondary_ok':y>=.97*max(x,z),'noise': max(x,z)/min(x,z)-1}
        primary='prefill_4k_tps' if c.split('-')[:2]==b.split('-')[:2] and c.split('-')[2]!=b.split('-')[2] else 'decode_tps'
        gain=thresholds[primary];passed=parity and gain['worst_gain']>max(.01,gain['noise']) and all(v['secondary_ok'] for v in thresholds.values()); result=dict(control=c,candidate=b,rows=rows,parity=parity,primary=primary,metrics=thresholds,passed=passed);(d/'decision.json').write_text(json.dumps(result,indent=2)); print(json.dumps({k:result[k] for k in ('control','candidate','parity','metrics','passed')}),flush=True)
if __name__=='__main__':main()
