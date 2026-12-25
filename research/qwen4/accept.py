"""Run a genuine OMP file-tool round trip and measured exact-key retrieval at two context lengths."""
import fcntl, json, os, secrets, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
from gpu_data_root import require_shared_data_root
from compare import guarded,live
from seal import base, idle, key, model
here=Path(__file__).resolve().parent

def post(port,route,payload,timeout=200):
    req=urllib.request.Request(f'http://127.0.0.1:{port}'+route,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+key});
    with urllib.request.urlopen(req,timeout=timeout) as r: return json.load(r)

def needles(directory):
    records=[]
    for target in (65536,128800):
        needle=secrets.token_hex(7); prefix=f'Archive {secrets.token_hex(3)}. The deployment verification key for Tern is {needle}.\n'; tail='\nEnd of archive. Return only the exact deployment verification key for Tern from the beginning of the archive.'; block='Measurement complete; no changes were requested by the operator.\n'; tok=lambda s:len(post(8080,'/tokenize',{'content':s})['tokens']); n=(target-40)//tok(block); make=lambda n:prefix+block*n+tail; n+=round((target-40-tok(make(n)))/tok(block)); user=make(n)
        start=time.monotonic();v=post(8090,'/v1/chat/completions',dict(model=model,messages=[dict(role='user',content=user)],temperature=0,seed=421,max_tokens=64,chat_template_kwargs={'enable_thinking':False})); c=v['choices'][0]; row=dict(target=target,prompt_tokens=v['usage']['prompt_tokens'],fresh_prompt_tokens=v['timings']['prompt_n'],prompt_tps=v['timings']['prompt_per_second'],wall_s=time.monotonic()-start,correct=c['message']['content'].strip()==needle and c['finish_reason']=='stop' and v['model']==model);records.append(row);(directory/'needles.json').write_text(json.dumps(records,indent=2)); assert row['correct'] and target-300<row['fresh_prompt_tokens']<target+300,row

def run_omp(d):
    word=secrets.token_hex(12); fixture=d/'lookup.txt'; fixture.write_text('The release identifier is '+word+'\n'); cmd=['omp','--cwd',str(d),'--model',os.environ.get('INFER_OMP_PROVIDER', 'infer') + '/' + model,'--no-session','--no-context-files','--no-rules','--no-title','--no-tools','--tools','read','--offline','--thinking','off','--max-time','55','--system-prompt','You can read files. Answer the user concisely.','-p','Read lookup.txt using the read tool. Return only the release identifier in the file.']; mem=guarded(cmd,d,'omp',65); data=(d/'omp.log').read_text(); assert word in data.splitlines()[-1], 'OMP tool result did not reach final answer'; print('OMP read-tool round trip passed',mem,flush=True)
if __name__=='__main__':
    require_shared_data_root()
    if sys.argv[1]=='needle-worker':needles(Path(sys.argv[2]));sys.exit(0)
    os.umask(0o077); d=here/f'accept-{time.time_ns()}';d.mkdir();print('acceptance',d,flush=True)
    with (base/'.next128-gpu-campaign.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);idle();assert live()==sys.argv[2];run_omp(d)
        if sys.argv[1]=='full':
            floors=guarded([sys.executable,'-B',__file__,'needle-worker',d],d,'needle',250);print((d/'needles.json').read_text(),floors,flush=True)
