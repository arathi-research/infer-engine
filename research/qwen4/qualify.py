"""Validate the fastest semantically correct candidate without changing the boot default."""
import fcntl,json,os,sys,time
from pathlib import Path
from gpu_data_root import require_shared_data_root
from accept import here,run_omp
from compare import guarded,live,select,restore
from seal import base,idle
if __name__=='__main__':
    p=Path(sys.argv[1]);v=json.loads((p/'decision.json').read_text()); arm=v['candidate']; summaries=[r['summary'] for r in v['rows']]; assert all(s['correct'] for s in summaries) and all(s['semantic_fingerprints']==summaries[0]['semantic_fingerprints'] for s in summaries);assert v['metrics'][v['primary']]['worst_gain']>v['metrics'][v['primary']]['noise']; assert all(x['secondary_ok'] for x in v['metrics'].values()); os.umask(0o077);d=here/f'qualify-{time.time_ns()}';d.mkdir();print('qualifying',arm,d,flush=True)
    require_shared_data_root()
    with (base/'.next128-gpu-campaign.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);idle(); original=live();assert original==v['control'];
        try:
            select(arm,d); run_omp(d);floor=guarded([sys.executable,'-B',here/'accept.py','needle-worker',d],d,'needle',250); needles=json.loads((d/'needles.json').read_text());assert len(needles)==2 and all(r['correct'] for r in needles); receipt=dict(candidate=arm,source=str(p),exact_panel=v['parity'],omp_tool=True,needles=needles,resources=floor);(d/'qualified.json').write_text(json.dumps(receipt,indent=2)); print(json.dumps(receipt),flush=True)
        finally: restore(original,d)
