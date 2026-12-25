#!/usr/bin/env python3
"""Reproducible, one-owner 256K experiments on infer. All artifacts stay under D."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess as sp
import time

import deep256_host as h
import deep256_bounds as roof
from deep256_host import APP, D, R, S, MODEL, ALIAS, need, save, record, guard, now

CODE = 'code_decode_tps'
PROMPT = 'cold_128k_ttft_s'
LONG = 'continuation_240k_wall_s'
CACHED = 'cached_ttft_s'
FORK = '3c7556d8b940b6547927767161afed78926ca7e6'
BUILD = R/'deep256_build.sh'
PROFILES = ('DECODE_TIMING','PREFILL_TIMING','DRAFT_TIMING','COMMIT_TIMING','VERIFY_PROFILE')
FAMILIES = {
    'draft': (CODE, [('mtp','dec7'),('spec','3'),('spec','2'),('spec-min-p','0.35'),('mtp-q4','all')]),
    'residency': (LONG, [('kv-resident',str(k)) for k in (65536,32768,16384)]),
    'precision': (LONG, [('kv','int8'),('ple-gguf','q8')]),
    'cpu': (CODE, [('pool-workers','8'),('pool-affinity','p-cores')]),
    'prefill': (PROMPT, [('prefill','512'),('prefill','1024')]),
    'prefix': (CACHED, [('auto_strata_prefix',True)]),
    'selection': (LONG,[('STRATA_TOPK_SPLIT','1')]),
    'scores': (PROMPT, [('STRATA_SELECT_TWO_PASS','1'), *[('STRATA_SELECT_TWO_PASS_MIN',str(x)) for x in (4096,16384,32768)]]),
    'active': (PROMPT,[('STRATA_TOPK_ACTIVE_ANY','1'),('STRATA_TOPK_SAMPLE','1')]),
}


def changed(cfg,key,value):
    c = copy.deepcopy(cfg)
    if key.startswith('STRATA_'):
        c['extra_env'][key] = value
    elif key in ('auto_strata_prefix','exe'):
        c[key] = value
    else:
        flag = '--'+key
        args = c['args']
        if flag in args:
            args[args.index(flag)+1] = value
        else:
            args.extend((flag,value))
    return c


def arg(cfg, key, default=None):
    flag = '--'+key
    args = cfg['args']
    return args[args.index(flag)+1] if flag in args else default


def stamp(path):
    s = path.stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def assets(run,cfg):
    root = Path(arg(cfg,'pack')).parent
    paths = [root, root.parent/'UD-IQ4_XS', root.parent/'MTP',Path(cfg['exe']),S/'build/helpfix/help-format.patch',S/'repo/terminal/serve']
    known = run/'control.sha256'
    if not known.exists():
        with known.open('x') as out:
            for path in paths:
                for f in sorted(path.rglob('*')) if path.is_dir() else [path]:
                    if f.is_file() and f.suffix!='.pyc':
                        print(guard.sha(f),f,sep='  ',file=out)
        known.chmod(0o400)
    hashes = {p:k for k,p in (s.split('  ',1) for s in known.read_text().splitlines())}
    provenance = guard.load(root.parent/'verified.json')
    need(provenance['verified'] and provenance['revision']=='85a51187d937d87d799be9a10fa30732ee31432c','weight provenance')
    for f in provenance['files']:
        need(hashes[str(root.parent/f['path'])]==f['publisher_sha256']==f['verified_sha256'],'weight digest')
    for p in (run/'compatibility.json',run/'build/strata',R/'deep256_host.py',R/'run_deep256.py',R/'deep256_panel.py',R/'panel.py',BUILD,
              R/'deep256_probe.cu',R/'deep256_bounds.py',R/'deep256_fixture_pool.py',APP/'scripts/picker_local_native.py',
              S/'repo/terminal/tools/strata_tokenizer.py',S/'repo/terminal/tools/gguf_reader.py'):
        hashes[str(p)] = guard.sha(p)
    for variant in ('early','warp'):
        build = run/('build-'+variant)
        if (build/'outputs.sha256').exists():
            sp.run([BUILD,'build',run,variant],check=True)
            for name in ('strata','outputs.sha256','inputs.sha256'):
                hashes[str(build/name)] = guard.sha(build/name)
    hashes[str(R/'deep256_traces.py')] = guard.sha(R/'deep256_traces.py')
    compatibility = guard.load(run/'compatibility.json')
    pending = set()
    for family in ('mtp','ple'):
        item = compatibility[family]
        if item['eligible']:
            path = Path(item['path'])
            pending.update(path.iterdir() if path.is_dir() else [path])
    published = {}
    for name,entry in compatibility.items():
        if name.startswith('official_') and entry['eligible']:
            for path,sha in entry['sha256_by_path'].items():
                if Path(path).is_file():
                    published[path] = sha
                    if path not in hashes:
                        pending.add(Path(path))
    # Concurrent SHA-256 streams only before GPU admission, one read per file.
    paths = sorted(pending,key=lambda p:-p.stat().st_size)
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes.update(zip(map(str,paths),pool.map(guard.sha,paths)))
    need(all(hashes[p]==sha for p,sha in published.items()),'official manifest mismatch')
    return {p:dict(sha256=sha,stamp=stamp(Path(p))) for p,sha in hashes.items()}


def prepare(run, panel):
    need(shutil.disk_usage(run).free>=16<<30,'disk reserve')
    need(guard.cmd('git','-C',str(S/'repo'),'rev-parse','HEAD').strip()==FORK,'wrong fork')
    cfg = h.control()
    need(h.native.qwen4_strata_selected_arm(MODEL)=='mtp1-sp4-kvk8v4-vr2048-pw13-pleram','noncontrol recipe')
    if (run/'configs/live-control.json').exists():
        need(guard.load(run/'configs/live-control.json')['cfg']==cfg,'native config drift')
    sp.run([BUILD,'build',run],check=True)
    f = panel.fixtures()
    files = assets(run,cfg)
    manifest = dict(source=FORK,cfg=cfg,geometry=roof.geometry(S/'repo/terminal',cfg),files=files,fixtures=f.digest,
                    families=FAMILIES,profiles=PROFILES,
                    compatibility=guard.load(run/'compatibility.json'),seed=173)
    mid = digest(manifest)
    dest = run/'configs'/(mid+'.json')
    if dest.exists():
        need(digest(guard.load(dest))==mid,'changed manifest')
    else:
        save(dest,manifest)
    link = run/'manifest.json'
    if link.exists():
        previous = digest(guard.load(link))
        need(link.samefile(run/'configs'/(previous+'.json')), 'unknown manifest')
        if previous!=mid:
            need(not (run/'winner.json').exists(),'cannot revise a qualified campaign')
            update = run/('.manifest-'+mid)
            os.link(dest,update)
            update.replace(link)
            record(run,'new-measurement-series',prior=previous,manifest=mid)
    else:
        os.link(dest,link)
    import deep256_fixture_pool as pool
    if not (run/'cpu-fixtures'/(mid+'.json')).exists():
        # Keep the low priority and affinity of tokenization out of the parent.
        sp.run([h.sys.executable,'-B',R/'deep256_fixture_pool.py','--run-dir',run],check=True)
    checksum = pool.load_into(f,run)
    record(run,'prepared',manifest=mid,fixtures=f.digest,counts=checksum,files=len(files))


def frozen(run, panel, live=False):
    manifest = guard.load(run/'manifest.json')
    need((run/'configs'/(digest(manifest)+'.json')).samefile(run/'manifest.json'),'manifest replaced')
    for path, data in manifest['files'].items():
        p = Path(path)
        if live and p == APP/'scripts/picker_local_native.py':
            continue
        need(stamp(p)==data['stamp'], 'manifest drift: '+p.name)
    need(live or h.control()==manifest['cfg'],'recipe drift')
    f = panel.fixtures()
    need(f.digest==manifest['fixtures'],'workload drift')
    import deep256_fixture_pool as pool
    pool.load_into(f,run)
    return manifest,f


def warm(mon,key):
    body = dict(messages=[dict(role='user',content='What is 6 times 7? Reply only with the integer.')],
                max_tokens=64,temperature=0,seed=173,chat_template_kwargs=dict(enable_thinking=False))
    t = now()
    with mon.lock:
        reply = h.request(8080,'/v1/chat/completions',key,body=dict(body,model=MODEL),timeout=120)
    choice, = reply['choices']
    need(reply['model']==MODEL and choice['finish_reason']=='stop' and choice['message']['content'].strip()=='42','warmup failed')
    mon.check()
    return now()-t


def fresh(run,label):
    work = run/(label+'-'+str(time.time_ns()))
    work.mkdir(mode=0o700)
    return work


def rehearse(run):
    work = fresh(run,'rehearsal')
    cfg = h.control()
    need(cfg==guard.load(run/'configs/live-control.json')['cfg'],'control changed')
    with h.window(run,work):
        trial = fresh(work,'control')
        with h.private_trial(trial,cfg,guard.sha(Path(cfg['exe']))) as (mon,key,startup):
            save(trial/'warmup.json', dict(startup_s=startup,warmup_s=warm(mon,key)))
    save(work/'passed.json',dict(restored=h.rt.selected_local_state()))
    record(run,'rehearsed',receipt=work.name)


def observe(work):
    log = (work/'engine.log').read_text(errors='replace')
    hits = re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)',log)
    drafts = re.findall(r'drafts accepted (\d+) of (\d+)',log)
    def totals(rows):
        return [sum(int(pair[i]) for pair in rows) for i in range(2)]
    rows = [json.loads(line) for line in (work/'resources.jsonl').read_text().splitlines()]
    cpu = [row['cpu'][0] for row in rows if row.get('cpu')]
    return dict(hits=totals(hits),drafts=totals(drafts),gpu_slots=re.findall(r'expert cache (\d+) slots',log),
                prefill=re.findall(r'prefill plan: chunk (\d+)',log),graphs=re.findall(r'capturing the (\d+)-token window',log),
                cpu_ticks=cpu[-1]['ticks']-cpu[0]['ticks'],read_bytes=cpu[-1]['read']-cpu[0]['read'],
                two_pass=re.findall(r'two-pass QSA select: (\d+) calls',log),
                checked=re.findall(r'two-pass check: (\d+) queries, (\d+) with ids',log),
                kv_streaming=re.findall(r'KV streaming: ([\d.]+)% .*? ([\d.]+) MiB read',log),
                step=re.findall(r'([\d.]+) tokens/window, ([\d.]+) ms/window',log),
                log_sha256=guard.sha(work/'engine.log'))


def safe_result(result,mon,startup):
    mon.check()
    result.update(startup_s=startup,gpu_free_min_mib=mon.minimum,mem_available_min=mon.available,
                  safety_ok=mon.minimum>=1536 and mon.available>=8<<30)
    return result


class Campaign:
    def __init__(self,run,work,panel,manifest,fixtures):
        self.run,self.work,self.p,self.m,self.f = run,work,panel,manifest,fixtures
        self.deadline = now()+8*3600
        self.base = manifest['cfg']
        self.i = 0

    def arm(self,name,cfg,*,primary=CODE,full=False,profile=False):
        self.i+=1
        arm = f'{self.i:03}-{name}'
        work = self.work/arm
        work.mkdir()
        need(not h.cancelled.is_set() and now()<self.deadline,'campaign deadline or interrupt')
        need(shutil.disk_usage(self.run).free>=16<<30,'disk reserve')
        save(work/'config.json',dict(cfg=cfg,primary=primary,full=full,profile=profile,fixtures=self.f.digest,manifest=digest(self.m)))
        record(self.run,'launch',arm=arm,work=work)
        h.coord.set_gpu_state('running',arm,self.run.name,'deep256')
        binary = self.m['files'][cfg['exe']]['sha256']
        with h.private_trial(work,cfg,binary) as (mon,key,startup):
            graph = warm(mon,key)
            save(work/'warmup.json', dict(startup_s=startup,warmup_s=graph))
            def chat(body):
                need(now()<self.deadline,'deadline')
                result = mon.chat(key,body)
                append_sample(work,result)
                # Synthetic model replies only. Never persist credentials, prompts or ephemeral call IDs.
                if full:
                    h.append(work/'answers.jsonl',**{k:result[k] for k in ('content','tool_name','tool_args','finish')})
                return result
            if profile:
                result = dict(samples=self.p.run_profile(chat,self.f))
            else:
                result = self.p.run_panel(chat,self.f,full=full,primary=primary)
            save(work/'panel.json',result)
        result = safe_result(result,mon,startup)
        result['observation'] = observe(work)
        result['arm'] = arm
        save(work/'result.json',result)
        record(self.run,'measured',arm=arm,valid=result.get('valid'),summary=result.get('summary'),min_mib=mon.minimum)
        return result

    def compare(self,tag,inc,cand,primary,lossless,*,full=False):
        block = 3600 if full else (1500 if primary==PROMPT else 800 if primary==LONG else 420)
        need(now()+block<self.deadline,'insufficient block time')
        panels = [self.arm(tag+'-'+label,cfg,primary=primary,full=full) for label,cfg in (('A1',inc),('B',cand),('A2',inc))]
        decision = self.p.decide(*panels,primary=primary,lossless=lossless)
        save(self.work/(tag+'-decision.json'),decision)
        record(self.run,'decision',arm=tag,passed=decision['passed'],reason=decision.get('reasons'))
        return decision,panels

    def prior_diagnostic(self,name,cfg):
        # Reuse only completed diagnostic evidence, never timed A/B/A arms.
        from deep256_traces import released
        for work in sorted(self.run.glob('campaign-*/[0-9][0-9][0-9]-'+name),reverse=True):
            if (work/'quarantine.json').exists() or not (work/'result.json').is_file() or not released(work):
                continue
            saved = guard.load(work/'config.json')
            if saved['cfg']!=cfg:
                continue
            if saved['fixtures']!=self.f.digest and not saved['profile']:
                continue
            if guard.load(work/'owner.json')['boot']!=h.rt.boot_id():
                continue
            eff = guard.load(work/'effective.json')
            if eff['sha256']!=self.m['files'][cfg['exe']]['sha256']:
                continue
            old = guard.load(self.run/'configs'/(saved['manifest']+'.json'))
            result = guard.load(work/'result.json')
            exempt = {R/'run_deep256.py',R/'deep256_bounds.py',R/'deep256_host.py'}
            if saved['profile']:
                # Growth fixtures may change independently. Require identical measured profile inputs.
                targets = (32768,128000,240000)
                actual = [(s['target'],s['prompt_sha256'],s['budget'],s['correct']) for s in result['samples']]
                expected = []
                for n in targets:
                    req = self.f.code(n,'profile-'+str(n))
                    expected.append((n,self.f.measure(req)[0],req['max_tokens'],True))
                if actual!=expected:
                    continue
                exempt.add(R/'deep256_panel.py')
            if digest(old)!=saved['manifest'] or any(self.m['files'].get(p)!=v for p,v in old['files'].items()
                if Path(p) not in exempt):
                continue
            if result['safety_ok'] and not guard.load(work/'safety.json')['error'] and (saved['profile'] or result['valid']):
                record(self.run,'prior-diagnostic',arm=name,source=work)
                return result
        return None

    def kernel_checks(self,base):
        self.kernel_trials = []
        if not base.get('rows'):
            return
        for variant in ('early','warp'):
            exe = str(self.run/('build-'+variant)/'strata')
            if exe not in self.m['files']:
                continue
            h.clients()
            h.unowned(h.rt)
            path = self.work/('cuda-'+variant+'.log')
            with path.open('x') as out:
                p = sp.run([BUILD,'parity',self.run,variant],stdout=out,stderr=sp.STDOUT,timeout=1800)
            h.unowned(h.rt)
            h.clients()
            row = path.read_text().splitlines()[-1]
            data = json.loads(row) if row.startswith('{') else {}
            if p.returncode or not data.get('ok') or data['binary_sha256']!=self.m['files'][exe]['sha256']:
                record(self.run,'excluded',arm=variant,reason='missing parity or binary proof')
                continue
            def gain(size,stage):
                a,b = [x['rows'][size]['split_us'][stage] for x in (base,data)]
                return [round(x/y-1,5) for x,y in zip(a,b)]
            gains = {s:{stage:gain(s,stage) for stage in ('topk','layer')} for s in base['rows']}
            record(self.run,'kernel-parity',arm=variant,ok=True,gains=gains)
            long_gains = gains['250000']
            if min(statistics.median(long_gains[k]) for k in ('layer','topk'))>.01:
                self.kernel_trials.append((variant,exe))
            else:
                record(self.run,'excluded',arm=variant,reason='no median long-context layer and selection gain above 1%')

    def trace_cuda(self):
        nsys = shutil.which('nsys')
        if not nsys:
            record(self.run,'excluded',arm='nsys',reason='not installed')
            return
        for split in ('0','1'):
            h.unowned(h.rt)
            h.clients()
            out = self.work/('nsys-'+split)
            env = dict(os.environ,STRATA_TOPK_SPLIT=split,STRATA_QSA_ROWS='1',
                       LD_LIBRARY_PATH=self.base['lib_dirs'][0],TMPDIR=str(self.work))
            with out.with_suffix('.log').open('x') as log:
                proc = sp.run([nsys,'profile','--sample=none','--cpuctxsw=none','--trace=cuda',
                               '--cuda-graph-trace=node','--cuda-memory-usage=true','-o',out,
                               self.run/'build/qsa_rows_bench','--ctx','250000','--max-context','262144',
                               '--iters','10','--no-dense'],env=env,stdout=log,stderr=sp.STDOUT,timeout=120)
            record(self.run,'trace',arm='nsys-'+split,exit_code=proc.returncode)
            h.unowned(h.rt)

    def profile(self,control,cuda):
        hits,total = control['observation']['hits']
        need(total>0,'missing native routing counts')
        for name in PROFILES:
            cfg = changed(self.base,'STRATA_'+name,'1')
            # The serving code prints the verifier event report only inside dec_timing.
            if name=='VERIFY_PROFILE':
                cfg = changed(cfg,'STRATA_DECODE_TIMING','1')
            if name=='DECODE_TIMING':
                cfg = changed(cfg,'STRATA_SPEC_DEPTH','1')
            result = self.prior_diagnostic(name,cfg) or self.arm(name,cfg,profile=True)
            if name=='DECODE_TIMING' and cuda.get('probe'):
                obs = result['observation']
                step = list(map(float,obs['step'][-1])) if obs['step'] else [None,None]
                rates = {s['target']:s['wall_decode_tps'] for s in result['samples']}
                rates[512] = control['summary'][CODE]
                save(self.work/'bounds.json',roof.bounds(self.m['geometry'],cuda['probe'],hits/total,
                     measured_tps=rates,step_tokens=step[0],step_ms=step[1]))

    def candidate(self,cfg,key,value,control):
        compatible = self.m['compatibility']
        if key in ('mtp','ple-gguf'):
            asset = compatible['mtp' if key=='mtp' else 'ple']
            need(asset['eligible'],'incompatible asset')
            value = asset['path']
            if key=='ple-gguf':
                need(control['mem_available_min'] >= 18<<30, 'insufficient +9.54 GiB PLE budget')
        if key=='kv' and not arg(cfg,'kv-resident'):
            need(control['gpu_free_min_mib']>=1536+608,'int8 KV safety projection')
        if key.startswith('pool-'):
            hits,total = control['observation']['hits']
            need(total>hits and control['observation']['cpu_ticks']>0,'no expert misses or CPU work')
        if key=='STRATA_SELECT_TWO_PASS_MIN':
            need(cfg['extra_env'].get('STRATA_SELECT_TWO_PASS')=='1','two-pass not retained')
        if key=='STRATA_TOPK_SAMPLE':
            need(cfg['extra_env'].get('STRATA_TOPK_ACTIVE_ANY')=='1','counted path inactive')
        if key=='prefill':
            need(value not in control['observation']['prefill'],'duplicate auto chunk')
        return changed(cfg,key,value)

    def tune(self,control,cuda):
        inc = self.base
        for family,(primary,changes) in FAMILIES.items():
            noise = 0
            for key,val in changes:
                tag = family+'-'+key+'-'+str(val)
                gate = {'selection':'split','scores':'two_pass','active':'active'}.get(family)
                if gate and not cuda.get(gate):
                    record(self.run,'excluded',arm=tag,reason='missing kernel parity')
                    continue
                if noise==3:
                    record(self.run,'excluded',arm=tag,reason='three within-noise changes')
                    break
                try:
                    cand = self.candidate(inc,key,val,control)
                except h.Blocked as exc:
                    record(self.run,'excluded',arm=tag,reason=str(exc))
                    continue
                if key=='STRATA_SELECT_TWO_PASS':
                    check = self.arm('check-two-pass',changed(cand,'STRATA_SELECT_TWO_PASS_CHECK','1'),profile=True)
                    obs = check['observation']
                    if not obs['two_pass'] or not obs['checked'] or any(int(b) or not int(a) for a,b in obs['checked']):
                        record(self.run,'excluded',arm=tag,reason='missing or mismatched native two-pass IDs')
                        continue
                lossless = family in ('prefix','selection','scores','active','residency')
                decision,rows = self.compare(tag,inc,cand,primary,lossless)
                if decision['passed'] and decision.get('repeat_required'):
                    decision,rows = self.compare(tag+'-repeat',inc,cand,primary,lossless)
                obs = rows[1]['observation']
                if (family=='residency' and not obs['kv_streaming']) or (family=='scores' and not obs['two_pass']):
                    record(self.run,'excluded',arm=tag,reason='unproven activation')
                    continue
                if decision['passed']:
                    inc = cand
                    noise = 0
                elif decision.get('valid'):
                    noise += 1
                if key=='kv-resident' and not decision['passed'] and rows[1]['gpu_free_min_mib']<=control['gpu_free_min_mib']:
                    break
        if inc['extra_env'].get('STRATA_TOPK_SPLIT')=='1':
            for variant,exe in self.kernel_trials:
                # The isolated patches are alternatives. Never combine them.
                candidate = changed(inc,'exe',exe)
                decision,_ = self.compare('kernel-'+variant,inc,candidate,LONG,True)
                if decision['passed'] and decision['repeat_required']:
                    decision,_ = self.compare('kernel-'+variant+'-repeat',inc,candidate,LONG,True)
                if decision['passed']:
                    inc = candidate
        return inc

    def fixed_draft(self):
        # Isolate the head from timing-dependent CPU/GPU routing and verify batch sizes.
        fixed = changed(self.base,'STRATA_DETERMINISTIC','1')
        draft = self.candidate(fixed,'mtp','dec7',None)
        draft = changed(draft,'mtp',str(pin_draft(Path(arg(draft,'mtp')))))
        save(self.work/'repeatability-plan.json',dict(control=fixed,challenger=draft,
             primary=CODE,workload=self.f.digest,order=['control','draft','control']*2,
             gate='both brackets pass and match fingerprints before full stock comparison; repeat large wins'))
        previous = None
        for n in (1,2):
            decision,arms = self.compare('fixed-draft-'+str(n),fixed,draft,CODE,False)
            for row in arms:
                log = self.work/row['arm']/'engine.log'
                need('deterministic mode ON' in log.read_text() and min(row['observation']['drafts'])>0,
                     'unproven deterministic routing or inactive draft')
            left,trial,right = [row['fingerprints'] for row in arms]
            if left!=right or (previous and previous!=(left,trial)):
                record(self.run,'unqualified',reason='nonrepeatable deterministic outputs')
                return
            previous = left,trial
            if not decision['passed']:
                record(self.run,'unqualified',reason=decision['reasons'])
                return
        # A fixed split also moves all missed experts onto the GPU. If that
        # costs throughput, isolate just the head with stock adaptive routing.
        for mode, cfg in [('fixed',draft), ('adaptive',changed(self.base,'mtp',arg(draft,'mtp')))]:
            tag = mode+'-vs-stock'
            decision,arms = self.compare(tag,self.base,cfg,CODE,False,full=True)
            if decision['repeat_required']:
                decision,other = self.compare(tag+'-repeat',self.base,cfg,CODE,False,full=True)
                if mode=='fixed':
                    need(arms[1]['fingerprints']==other[1]['fingerprints'],'nonrepeatable full draft outputs')
            record(self.run,mode+'-holdout',passed=decision['passed'],reason=decision['reasons'])
            if decision['passed']:
                return cfg
            if not decision['valid'] or decision['paired_losses']:
                return

    def execute(self):
        with (self.work/'cuda.log').open('x') as out:
            p = sp.run([BUILD,'parity',self.run],stdout=out,stderr=sp.STDOUT,timeout=1800)
        record(self.run,'cuda',exit_code=p.returncode)
        h.unowned(h.rt)
        raw = (self.work/'cuda.log').read_text().splitlines()
        cuda = json.loads(raw[-1]) if raw and raw[-1].startswith('{') else {}
        need(cuda.get('probe'), 'missing hardware measurement')
        if cuda.get('split'):
            self.trace_cuda()
        self.kernel_checks(cuda)
        control = self.prior_diagnostic('control',self.base) or self.arm('control',self.base)
        need(control['safety_ok'],'unsafe control')
        self.profile(control,cuda)
        # A long control is never reused as either bookend of a promotion decision.
        rejected = control['summary']['failures']
        if control['valid']:
            try:
                long_control = self.prior_diagnostic('retention-control',self.base) or self.arm('retention-control',self.base,full=True)
            except self.p.Invalid as exc:
                rejected = [str(exc)]
            else:
                need(long_control['safety_ok'],'unsafe 256K retention control')
                rejected = long_control['summary']['failures']
        if rejected:
            record(self.run,'unqualified',reason=rejected)
            if cuda.get('split') and cuda.get('rows'):
                split = changed(self.base,'STRATA_TOPK_SPLIT','1')
                for label,cfg in (('A1',self.base),('B',split),('A2',self.base)):
                    self.arm('diagnostic-split-'+label,cfg,profile=True)
            raise h.Blocked('invalid retention control; diagnostics only')
        candidate = self.tune(control,cuda)
        for family in ('official_iq4','official_balanced','official_balanced_iq4_ple',
                       'official_iq4_dflash2','official_balanced_dflash2'):
            overlay = self.m['compatibility'][family]
            if not overlay['eligible']:
                record(self.run,'excluded',arm=family,reason=overlay.get('reason','incompatible'))
                continue
            official = self.base | overlay['cfg']
            decision,arms = self.compare(family,self.base,official,CODE,False)
            if family.endswith('_dflash2') and min(arms[1]['observation']['drafts'])<=0:
                record(self.run,'excluded',arm=family,reason='missing DFlash2 acceptance')
                continue
            if decision['passed']:
                decision,_ = self.compare(family+'-holdout',self.base,official,CODE,False,full=True)
                if decision['passed']:
                    candidate = official
        if arg(candidate,'mtp')==str(self.run/'mtp-dec7'):
            candidate = changed(candidate,'mtp',str(pin_draft(self.run/'mtp-dec7')))
        rebuild = changed(self.base,'exe',str(self.run/'build/strata'))
        challenger = candidate if candidate!=self.base else rebuild
        decision,rows = self.compare('final',self.base,challenger,CODE,candidate==self.base,full=True)
        a,b,c = rows
        need(all(x['valid'] and x['safety_ok'] for x in (a,c)),'unqualified original control')
        winner = self.base
        if candidate!=self.base and decision['passed']:
            winner = candidate
        elif candidate==self.base:
            need(b['valid'] and decision['parity'],'independent reconstruction failed')
        return winner


def append_sample(work,row):
    h.append(work/'requests.jsonl',**{k:row[k] for k in ('prompt_tokens','completion_tokens','cached_tokens','finish',
             'ttft_s','visible_ttft_s','wall_s','wall_decode_tps','timings') if k in row})


def pin_draft(source):
    files = {f.name:guard.sha(f) for f in source.iterdir()}
    need(all(f.stat().st_mode&0o777==0o400 for f in source.iterdir()),'draft not immutable')
    root = S/'deep256'
    root.mkdir(exist_ok=True,mode=0o700)
    target = root/digest(files)
    if not target.exists():
        tmp = fresh(root,'.pin')
        for name in files:
            os.link(source/name,tmp/name)
        tmp.rename(target)
    need(files=={f.name:guard.sha(f) for f in target.iterdir()},'permanent draft drift')
    return target


def publish(run, cfg, baseline):
    supported = changed(baseline,'spec',arg(cfg,'spec'))
    mq = arg(cfg,'mtp-q4','')
    if mq:
        supported = changed(supported,'mtp-q4',mq)
    path, files = None,{}
    if arg(cfg,'mtp')!=arg(baseline,'mtp'):
        path = Path(arg(cfg,'mtp'))
        need(path.is_relative_to(S/'deep256'), 'winning draft must be pinned and requalified')
        files = {f.name:dict(bytes=f.stat().st_size,sha256=guard.sha(f)) for f in path.iterdir()}
        supported = changed(supported,'mtp',str(path))
    deterministic = cfg['extra_env'].get('STRATA_DETERMINISTIC')=='1'
    if deterministic:
        need(path and arg(cfg,'spec')=='4' and not mq,'unsupported deterministic recipe')
        supported = changed(supported,'STRATA_DETERMINISTIC','1')
    need(supported==cfg,'recipe requires dedicated seal')
    save(run/'best-config.json',dict(model=MODEL,validated=True,baseline_validated=True,spec=int(arg(cfg,'spec')),
                                      mtp_q4=mq,mtp_path=path,mtp_files=files,deterministic=deterministic))


def verify(run,panel,manifest,f):
    work = fresh(run,'picker')
    cfg = h.control()
    need(cfg==guard.load(run/'winner.json'),'picker differs from winner')
    with guard.locks():
        row,owner = h.admit()
        save(work/'effective.json',h.attest(row,cfg,manifest['files'][cfg['exe']]['sha256']))
        payload = dict(model='qwen4-coder',messages=[dict(role='user',content='Return 42.')],max_tokens=4)
        h.request(8090,'/v1/chat/completions',body=payload,expected=401)
        key = h.live_key()
        h.request(8090,'/v1/chat/completions',key,body=payload,expected=503)
        mon = h.Monitor(h.rt,work,cfg,live=True)
        mon.owner=owner
        mon.thread.start()
        try:
            result = panel.run_panel(lambda b:mon.chat(key,b),f,full=True)
        finally:
            mon.stop()
        mon.check()
        save(work/'result.json',result)
        need(result['valid'] and h.admit()[1]==owner,'picker acceptance failed')
        record(run,'verified-live',receipt=work.name)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','verify-live'):
        mode.add_argument('--'+name,action='store_true')
    parser.add_argument('--run-dir',type=Path,required=True)
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument('--rehearse',action='store_true')
    trial.add_argument('--fixed-draft',action='store_true',help='--run only: qualify the pinned deterministic draft without installing it')
    args = parser.parse_args()
    need(not args.fixed_draft or args.run,'use --run --fixed-draft')
    run = args.run_dir
    need(run.parent==D and run.name.startswith('deep256-') and run.resolve()==run,'noncanonical path')
    if args.prepare and not run.exists():
        run.mkdir(mode=0o700)
        (run/'configs').mkdir()
    need(run.stat().st_uid==os.getuid() and run.stat().st_mode&0o777==0o700,'unsafe directory')
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_:h.cancelled.set())
    if args.rehearse:
        need(args.run,'use --run --rehearse')
        return rehearse(run)
    import deep256_panel as panel
    need(Path(panel.__file__).resolve().parent==R,'wrong panel origin')
    if args.prepare:
        return prepare(run,panel)
    manifest,f = frozen(run,panel,args.verify_live)
    if args.verify_live:
        return verify(run,panel,manifest,f)
    start = h.status()
    if start['preset']=='qwen4-strata-4x128k' and not start['busy']:
        h.switch(False)
    h.selected(h.status())
    if not any((proof.parent/'router-after.json').is_file() for proof in run.glob('rehearsal-*/passed.json')):
        rehearse(run)
    work = fresh(run,'campaign')
    try:
        with h.window(run,work):
            campaign = Campaign(run,work,panel,manifest,f)
            cfg = campaign.fixed_draft() if args.fixed_draft else campaign.execute()
        need(cfg is not None,'draft not qualified: '+work.name)
        publish(run,cfg,manifest['cfg'])
        save(run/'winner.json',cfg)
        record(run,'qualified',receipt=work.name)
    except BaseException as exc:
        record(run,'blocked',reason=type(exc).__name__+': '+str(exc)[:240])
        raise


if __name__=='__main__':
    main()
