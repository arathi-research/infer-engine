"""Install the Qwen4-only tuning release; do not stop the model or alter boot links."""
import json, os, stat, subprocess, sys, urllib.request
import os
from pathlib import Path
base = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'inference-skill-20261117')
sys.path.insert(0,str(base/'picker-iq3-v1'))
from deploy import APP, OLD, SRC, load, module, sha, write_file
sys.path.insert(0,str(SRC/'scripts'))
from coding_cpu_guard import locks
model = 'qwen4-35b-a3b'
key = load(Path.home()/'.config/strata/launch-presets/qwen3-8-flash-iq3_xxs-128k.json')['api_key']
def idle():
    def get(port,route):
        with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}{route}',headers={'Authorization':'Bearer '+key}),timeout=4) as r: return json.load(r)
    s=get(8090,'/status'); slots=get(8080,'/slots'); assert s['preset']==model and not s['busy'] and not s['switch_error']; assert len(slots)==1 and slots[0]['n_ctx']==131072 and not slots[0]['is_processing']
    assert not subprocess.check_output(['ss','-Hnt','state','established','( sport = :8090 or sport = :8080 )']).strip(), 'foreign client'
if __name__=='__main__':
    os.umask(0o077)
    prior=base/'picker-qwen4-default-v1'; release=base/'picker-qwen4-tuning-v1'; files=('quality-runtime.py','picker-local.py','picker_local_native.py')
    previous={**load(base/'picker-qwen4-v1/release.json')['files'],**load(prior/'release.json')['files']}
    if sys.argv[1:]==['promote']:
        prior=release; release=base/'picker-qwen4-tuned-default-v1'; files=('quality-runtime.py','picker_local_native.py'); previous=load(prior/'release.json')['files']
    with locks(shared_switch=False):
        idle(); assert not release.exists(); store={}; modes={}; backups={}; rows={}; written=[]
        for name in files:
            src=SRC/'scripts'/name; dst=APP/'scripts'/name; assert src.resolve()==src and dst.resolve()==dst and sha(dst)==previous[name]['sha256'],name
            store[name]=src.read_bytes(); compile(store[name],str(src),'exec'); backups[name]=dst.read_bytes(); modes[name]=stat.S_IMODE(dst.stat().st_mode); rows[name]={'before_sha256':sha(dst),'sha256':sha(src)}
        for arm in ('e12-t13-u256','e8-t13-u256','e4-t13-u256','invalid'):
            p=subprocess.run([sys.executable,'-B',SRC/'scripts/picker-local.py','preflight',model],env=dict(os.environ,QWEN4_TRIAL_ARM=arm),capture_output=True); assert (p.returncode==0)==(arm!='invalid'),arm
        stage=release/'staging'; stage.mkdir(mode=0o700,parents=True)
        for n in files: write_file(stage/n,store[n],0o400)
        write_file(release/'release.json',(json.dumps(dict(predecessor_sha256=sha(prior/'release.json'),files=rows),indent=2)+'\n').encode(),0o400)
        try:
            for n in files:
                dst=APP/'scripts'/n; assert sha(dst)==rows[n]['before_sha256']; write_file(dst,store[n],modes[n]); written.append(n)
            rt=module()
            for target in ('qwen4-35b-a3b','iq3','q2','sglang'): assert rt.picker_authority(target)==OLD,target
            idle()
        except BaseException:
            for n in reversed(written):
                dst=APP/'scripts'/n; assert sha(dst)==rows[n]['sha256'];write_file(dst,backups[n],modes[n])
            raise
    print('Verified sealed deployment, original boot links and running model retained:',release)
