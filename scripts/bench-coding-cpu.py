#!/usr/bin/env python3
"""Opt-in local coding workflow comparison. No installation or boot changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import pwd
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import coding_cpu_schedule as schedule
import coding_cpu_score as score

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ['INFER_DATA_DIR']) / 'inference-skill-20261117'


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def fresh(path):
    path = path.absolute()
    if path.parent.resolve(strict=True) != path.parent or path.is_symlink():
        raise ValueError('output path cannot traverse symlinks or ..')
    path.mkdir(mode=0o700, exist_ok=False)
    return path


def freeze(root, *, iq3_slots=False, qualification=False, loaded_accept=False):
    from coding_cpu_guard import IQ_CFG, IQ_PRESET, SEALED
    if not (iq3_slots or qualification):
        from coding_cpu_sidecar import freeze_inputs
        try:
            helper_inputs={'sha256':freeze_inputs()}
        except (RuntimeError,OSError) as exc:
            helper_inputs={'ineligible':str(exc)}
        save(root/'helper-inputs.json',helper_inputs)
    fixture = HERE.parent/'fixtures/quality128'
    workloads = BASE/'next128-v1/workloads'
    config = Path.home()/'.config/strata'
    installed = Path.home()/'app/infer-server/scripts'
    paths = [Path(__file__), HERE/'eval-quality.py', HERE/'quality_sandbox.py', HERE/'coding_policy_v1.py',
             installed/'context-router.py', installed/'picker_paging.py', HERE/'picker_paging.py',
             fixture/'manifest.json', fixture/'judge.py', IQ_PRESET, BASE/'picker-iq3-v1/verification/result.json',
             installed/'quality-runtime.py', installed/'picker-local.py', installed/'switch-engine.sh']
    units = ['infer-context-router.service','strata-iq3.service']
    trees = [fixture/'tasks'/job for job in score.TASKS[17]]
    deployment = {}
    if loaded_accept:
        from coding_cpu_loaded_deploy import campaign_inputs
        deployment = campaign_inputs()
        paths.extend(map(Path, deployment))
        paths.extend(HERE/f'coding_cpu_{p}.py' for p in ('loaded','loaded_deploy','loaded_check'))
    if iq3_slots or qualification:
        pieces = ['episode','guard','router_evidence','accept','schedule','score','grant','ipc_check','transition']
        paths += [IQ_CFG, *(HERE/f'coding_cpu_{piece}.py' for piece in pieces)]
    if qualification:
        import coding_cpu_episode as engine
        for task in score.HOLDOUT[17]:
            engine._heldout().task(task)  # heldout.py verifies its complete pinned input tree
        engine._heldout()._sandbox()  # checks the published sandbox digest; does not start a check
        iq, = (c for c in read_json(SEALED/'candidates.json')['candidates'] if c['id']=='iq3xxs')
        paths.append(Path(iq['config_path']).expanduser())
        model = BASE/'models/Qwen3.8-27B-EXL3-SC-4.00bpw-H5'
        paths += [*(HERE/f'coding_cpu_{p}.py' for p in ('audit','context','context_worker','qualification_check',
                                                        'fixed_check','socket_check','emitter_check','receiver_check',
                                                        'destroy','destroy_check','accept_check',
                                                        'accept_emit','accept_emit_check')),
                  HERE/'strata-0.1.45.3-accept.patch',
                  fixture/'context128.py', workloads/'heldout.py', workloads/'coding.py', config/'sglang-quality.json',
                  SEALED/'acceptance/identity_context.json', SEALED/'acceptance/startup_flags.json',
                  SEALED/'acceptance/production_S128_A.json', SEALED/'candidates.json',
                  BASE/'picker-iq3-v1/release.json', installed/'quality-sglang-launch-v1.py',
                  Path(os.environ['INFER_SGLANG_EVIDENCE_PINS']), model/'config.json',
                  model/'model.safetensors.index.json', model/'quantization_config.json']
        units.append('sglang-quality.service')
        trees.append(workloads/'heldout_data')
    elif not iq3_slots:
        model = BASE/'models/Qwen3.8-27B-EXL3-SC-4.00bpw-H5'
        paths += [*HERE.glob('coding_cpu_*.py'), workloads/'heldout.py', workloads/'coding.py',
                  config/'sglang-quality.json', Path(os.environ['INFER_SGLANG_EVIDENCE_PINS']),
                  model/'config.json', model/'quantization_config.json']
        units.append('sglang-quality.service')
        trees.append(workloads/'heldout_data')
    paths += [Path.home()/'.config/systemd/user'/name for name in units]
    for tree in trees:
        paths.extend(p for p in tree.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    def command(args):
        return subprocess.check_output(args,text=True,timeout=10).strip()
    def cgvalue(file):
        return file.read_text().strip() if file.is_file() else None
    cgroup = Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().partition('::')[2].lstrip('/')
    limits = {str(p):{k:cgvalue(p/k) for k in ('memory.max','memory.swap.max','cpu.max','cpuset.cpus.effective')}
              for p in (cgroup,*cgroup.parents) if p.is_relative_to('/sys/fs/cgroup')}
    save(root/'freeze.json',dict(sha256={str(p):digest(p) for p in sorted(set(paths))},
         python=platform.python_version(),kernel=platform.release(),affinity=sorted(os.sched_getaffinity(0)),limits=limits,
         topology=command(['lscpu','-p=CPU,CORE,SOCKET,NODE']),bwrap=command(['bwrap','--version']),
         systemd=command(['systemctl','--version']).splitlines()[0],gpu=command(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader']),
         total_ram=Path('/proc/meminfo').read_text().splitlines()[0],boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
    if loaded_accept:
        manifest = read_json(root/'freeze.json')
        require(all(manifest['sha256'][p] == sha for p,sha in deployment.items()), 'deployment changed at freeze')
        manifest['deployment'] = deployment
        save(root/'freeze.json',manifest)


def cell(arm, seed, tasks, phase):
    return dict(phase=phase,arm=arm,seed=seed,tasks=tasks,tags={t:secrets.token_hex(8) for t in tasks},status='not_run')


def measure(root, g, row):
    arm,seed = row['arm'],row['seed']
    print(f"{row['phase']} {arm} seed={seed}: preparing",flush=True)
    row['status']='preparing'
    if arm=='F':
        missing=json.loads((root/'helper-inputs.json').read_text()).get('ineligible')
        if missing:
            g.check()
            row.update(status='helper_ineligible',reason=missing)
            return
    cold = time.monotonic()
    preset = 'strata-iq3' if arm in 'CD' else 'sglang-quality'
    if g.loaded_accept and arm in 'CD':
        preset = 'iq3-accept-qual'
    selection = g.prepare(preset)
    row['selection'] = selection
    row['selection_verified'] = isinstance(selection,dict) and selection.get('verified') is True
    if not row['selection_verified']:
        raise RuntimeError('missing verified picker selection')
    row['selection_warmup_s']=time.monotonic()-cold
    with g.lease():
        helper = None
        try:
            if arm=='F':
                from coding_cpu_sidecar import Helper, HelperUnavailable
                directory=fresh(root/f"helper-{row['phase']}-{seed}")
                helper=Helper(directory)
                try:
                    load=time.monotonic(); row['helper_start']=helper.start(); row['helper_load_s']=time.monotonic()-load
                    g.helper=helper
                except HelperUnavailable as exc:
                    row.update(status='helper_ineligible',reason=str(exc))
                    g.check()
                    return
            g.check()
            try:
                g.begin_batch(arm)
                row['status']='running'
                directory=root/row['phase']/arm/str(seed)
                row.update(schedule.batch(arm,seed,row['tasks'],directory,row['tags'],g,helper.client if helper else None))
                field = 'preparation_to_verdict_s' if row['phase']=='iq3_slots' or g.qualification else 'cold_use_s'
                row[field]=row['end']-cold
            except (Exception, KeyboardInterrupt) as exc:
                row['operation_failure']=f'{type(exc).__name__}: {exc}'
                raise
            finally:
                if g.batch is not None:
                    row['guard']=g.end_batch()
            if row['guard'].get('valid') is not True:
                raise RuntimeError(row['guard'].get('error') or 'invalid block observer evidence')
            row['overlap_check_writer']=score.overlap(row['jobs'],{'check','judge'})
            row['overlap_adviser_writer']=score.overlap(row['jobs'],{'adviser'})
            row['status']='measured'
        finally:
            if helper:
                g.helper=None
                row['helper_stop']=helper.stop()
        g.check()
    print(f"{row['phase']} {arm} seed={seed}: {sum(v['passed'] for v in row['jobs'].values())}/{len(row['tasks'])}, {row['warm_s']:.2f}s",flush=True)


def campaign(root, *, iq3_slots=False):
    from coding_cpu_guard import Campaign, IQ, MODELS
    phase = 'iq3_slots' if iq3_slots else 'screen'
    blocks = score.IQ_BLOCKS if iq3_slots else score.BLOCKS
    rows=[cell(a,s,score.TASKS[s],phase) for s,order in blocks.items() for a in order]
    # Freeze opaque confirmation tags before seeing screening outcomes, too.
    possible={} if iq3_slots else {a:[cell(k,s,score.HOLDOUT[s],'confirm') for s in score.HOLDOUT for k in (('A',a) if s==17 else (a,'A'))] for a in ('B','D','F')}
    confirmation=[]; current=None; decision='A'; provisional=None; comparison={}; confirmation_proof=None
    failure=None; cleanup=None; admission=None
    os.environ['QUALITY_CAMPAIGN_ID']='cpu'+secrets.token_hex(10)
    design={phase:rows,'check_unit_prefix':os.environ['QUALITY_CAMPAIGN_ID']}
    if not iq3_slots:
        design['possible_confirmation']=possible
    save(root/'design.json',design)
    g=Campaign(root, initial_preset=IQ, allow_switch=False) if iq3_slots else Campaign(root)
    def stop(*_):
        raise InterruptedError('benchmark interrupted')
    signal.signal(signal.SIGTERM,stop)
    try:
        admission=g.admit(); freeze(root, iq3_slots=iq3_slots); g.check()
        for current in rows:
            measure(root,g,current)
            if iq3_slots:
                selection, guard = current['selection'], current['guard']
                if not (selection['preset']==guard['preset']==IQ and selection['switched'] is False and
                        selection['generation']==admission['original']['engine'] and
                        guard['invocation']==selection['generation']['invocation'] and
                        guard['terminal']==selection['terminal']==admission['terminal'] and
                        selection['warm']['model']==MODELS[IQ] and selection['warm']['answer']=='7'):
                    raise RuntimeError('measured block lacks fixed-IQ3 generation receipt')
            save(root/f'{phase}-progress.json',rows)
            current=None
        if not iq3_slots:
            provisional,comparison=score.screen(rows)
        if not iq3_slots and provisional!='A':
            confirmation=possible[provisional]
            for current in confirmation:
                measure(root,g,current); save(root/'confirm-progress.json',confirmation)
                current=None
            confirmed,confirmation_proof=score.confirm(confirmation,provisional)
            if confirmed: decision=provisional
    except (Exception,KeyboardInterrupt) as exc:
        failure=f'{type(exc).__name__}: {exc}'
        if current:
            current.update(status='invalid',reason=failure)
            failure=current.get('operation_failure',failure)
    finally:
        try:
            cleanup=g.finish()
        except (Exception,KeyboardInterrupt) as exc:
            cleanup={'restored':False,'reason':f'{type(exc).__name__}: {exc}'}
    if iq3_slots:
        verified = (admission is not None and admission.get('verified') is True and
                    all(cleanup.get(k) is True for k in ('restored','boot_unchanged','locks_free','owned_work_drained')) and
                    cleanup.get('actual_preset')==IQ and cleanup.get('selected_during_cleanup') is False and
                    cleanup.get('generation')==admission['original']['engine'] and cleanup.get('terminal')==admission['terminal'] and
                    (cleanup.get('verified_answer') or {}).get('model')==MODELS[IQ] and
                    cleanup['verified_answer'].get('answer')=='7')
        if not verified and not failure:
            failure=cleanup.get('reason') or 'missing pinned IQ3 cleanup evidence'
    if failure or not cleanup.get('restored'):
        decision='A'
    disposition=('admission_deferred' if not g.admitted else
                 'campaign_invalid' if failure or not cleanup.get('restored') else 'completed')
    for r in rows+confirmation:
        if r['status']=='not_run':
            r['reason']=failure or 'campaign did not reach this block'
    if iq3_slots:
        decision, contrast = score.iq3_slots(rows, verified and failure is None)
        for row in rows:
            partial = root/phase/row['arm']/str(row['seed'])/'verdicts.json'
            if row['status']=='invalid' and partial.is_file():
                row['partial_verdicts']=str(partial.relative_to(root))
        result=dict(mode=phase,cells=rows,summary=score.summary(rows),configured_permits={'C':1,'D':3},
                    paired_contrasts={'D_vs_C':contrast},disposition=disposition,first_failure=failure,
                    admission=admission,cleanup=cleanup,recommendation=decision,
                    scope='permit count on this maintenance panel only; no production selection or default change')
    else:
        contrasts={f'{b}_vs_{a}':score.compare(rows,b,a,score.BLOCKS) for a,b in ('AB','BC','CD','BE','EF','BF')}
        result=dict(screen=rows,summary=score.summary(rows),comparisons=comparison,provisional=provisional,
                    disposition=disposition,
                    paired_contrasts=contrasts,
                    confirmation=confirmation,confirmation_proof=confirmation_proof,first_failure=failure,cleanup=cleanup,
                    recommendation=decision,adopt_change=decision!='A',scope='small-app maintenance; primary configured for 131072')
    save(root/'result.json',result)
    print(json.dumps({'result':str(root/'result.json'),'failure':failure,'cleanup':cleanup,'recommendation':decision},default=str),flush=True)
    return 1 if failure or not cleanup.get('restored') else 0


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_json(path):
    return json.loads(path.read_bytes())


def preflight(root):
    require(Path.home() == Path(pwd.getpwuid(os.geteuid()).pw_dir) and
            (Path.home() / 'app/infer-server').stat().st_uid == os.geteuid(),
            'qualification must run as the deployed service owner with its HOME')
    require(root.stat().st_uid == os.getuid() and root.stat().st_mode & 0o077 == 0 and
            not root.is_symlink(), 'output must be private and owned by the service user')
    require(shutil.disk_usage(root).free >= 1 << 30, 'less than 1 GiB free on output filesystem')


def check_freeze(root, *, after_return=False):
    from coding_cpu_guard import IQ_CFG, SEALED
    manifest = read_json(root/'freeze.json')
    hashes = manifest['sha256']
    if 'deployment' in manifest:
        from coding_cpu_loaded_deploy import campaign_inputs
        require(campaign_inputs() == manifest['deployment'], 'deployed router/release authorities changed')
    for name, pinned in hashes.items():
        # The generated launch configuration belongs to an invocation. Its
        # replacement on return is checked by Campaign against IQ_PRESET.
        if not (after_return and Path(name) == IQ_CFG):
            require(digest(name) == pinned, 'frozen input changed: '+name)
    gate = read_json(SEALED/'acceptance/startup_flags.json')
    for key in ('config','launcher'):
        r = gate[key]
        require(gate['passed'] is True and hashes[r['path']] == r['sha256'], 'unverified sealed SC4 '+key)


def _stop(*_):
    raise InterruptedError('qualification interrupted or wall deadline reached')


def _cleanup(g):
    if g is None or g.stream is None:
        return {'restored':False,'actual_preset':None,'reason':'no campaign authority; no return attempted'}
    try:
        return g.finish()
    except (Exception,KeyboardInterrupt) as exc:
        return {'restored':False,'actual_preset':None,'reason':f'{type(exc).__name__}: {exc}'}


def clean_entry(admission, cleanup, *, switched):
    from coding_cpu_guard import IQ, MODELS, clean_slots
    try:
        original = admission['original']
        c = cleanup
        require(admission['verified'] is True and original['preset'] == c['actual_preset'] == IQ and
                all(c[k] is True for k in ('restored','locks_free','boot_unchanged','owned_work_drained','observer_stopped')) and
                not c['first_guard_failure'] and c['picker_busy'] is False and c['switch_error_present'] is False and
                c['selected_during_cleanup'] is switched, 'not a verified idle IQ3 return')
        require(c['router'] == original['router'] and c['boot'] == original['boot'] and
                c['boot_config'] == original['boot_config'], 'boot policy or router drift')
        require(c['generation']['unit'] == original['engine']['unit'] and
                c['terminal']['passed'] is True and c['terminal']['boot'] == original['boot'] and
                c['terminal']['preset'] == IQ and c['terminal']['invocation'] == c['generation']['invocation'] and
                c['verified_answer']['model'] == MODELS[IQ] and c['verified_answer']['answer'] == '7' and
                c['verified_answer']['dispatches'] == 1 and c['verified_answer']['finish_reason'] == 'stop' and
                not any(s['is_processing'] for s in clean_slots(c['slots'])), 'missing IQ3 identity, slots or warm answer')
        if switched:
            require((c.get('router_evidence') or {}).get('released') is True and
                    c['generation']['invocation'] != original['engine']['invocation'] and
                    c['terminal']['transaction'] != admission['terminal']['transaction'], 'missing receiver release or new IQ3 return')
        else:
            require(c['generation'] == original['engine'] and c['terminal'] == admission['terminal'], 'fixed invocation drift')
        return dict(engine=c['generation'], terminal=c['terminal'], router=c['router'], boot=c['boot'], boot_config=c['boot_config'])
    except (KeyError,TypeError,ValueError,RuntimeError):
        return None


def _pinned_cell(row, admission, first_sc, *, loaded_accept=False, first_iq=None):
    from coding_cpu_guard import IQ, SC, MODELS
    score.qualification_cell(row, loaded_accept=loaded_accept)
    selection = row['selection']
    wire = SC if row['arm']=='B' else IQ
    require(selection['warm']['model'] == MODELS[wire], 'wrong served model')
    if loaded_accept and wire == IQ:
        from coding_cpu_loaded import assert_candidate, accept_witnesses
        assert_candidate(selection, admission)
        require(selection['switched'] is (first_iq is None) and
                (first_iq is None or (selection['generation'] == first_iq['generation'] and
                                     selection['terminal'] == first_iq['terminal'])), 'candidate generation drift')
        row['writer_accepts'] = accept_witnesses(row, admission['original']['router'],
                required=(row['phase'],row['seed']) == ('screen',17))
        return
    if wire == IQ:
        require(selection['switched'] is False and selection['generation'] == admission['original']['engine'] and
                selection['terminal'] == admission['terminal'], 'IQ3 cell differs from admitted invocation')
    elif first_sc is None:
        require(selection['switched'] is True and selection['generation']['invocation'] != admission['original']['engine']['invocation']
                and selection['terminal']['transaction'] != admission['terminal']['transaction'], 'missing new SC4 invocation/terminal')
    else:
        require(selection['switched'] is False and selection['generation'] == first_sc['generation'] and
                selection['terminal'] == first_sc['terminal'], 'SC4 invocation changed between cells')


def audit(root, rows, cleanup):
    from coding_cpu_audit import reconcile
    if not (root/'guard.jsonl').is_file():
        return dict(verified=False, reason='no observed campaign')
    try:
        return reconcile(root, rows, cleanup)
    except (Exception,KeyboardInterrupt) as exc:
        return dict(verified=False, reason=f'{type(exc).__name__}: {exc}')


def seal_verdicts(root, row):
    path = root/row['phase']/row['arm']/str(row['seed'])/'verdicts.json'
    require(read_json(path) == json.loads(json.dumps(row['jobs'], allow_nan=False)),
            'worker verdict file differs from measured jobs')
    row['verdicts_path'] = str(path.relative_to(root))
    return row['verdicts_path'],digest(path)


def disposition(g, failure):
    if not failure:
        return 'completed'
    text = failure.lower()
    if '1 gib free' in text:
        return 'insufficient_disk'
    if 'service owner' in text or 'credential' in text or 'permission' in text:
        return 'authorization_deferred'
    if 'memavailable' in text or 'gpu free' in text or 'paging' in text or 'oom' in text or 'resource_violation' in text:
        return 'resource_alarm'
    if 'interrupted' in text:
        return 'interrupted'
    if g is None or not g.admitted:
        return 'admission_deferred'
    return 'guard_invalid' if g.first_error else 'campaign_invalid'


def actual_status(cleanup):
    status = {k:cleanup.get(k) for k in ('actual_preset','picker_busy','switch_error_present','locks_free',
              'boot_unchanged','owned_work_drained','observer_stopped','restored','first_guard_failure','reason')}
    status['picker_status_observed'] = cleanup.get('actual_preset') is not None
    status['picker_idle'] = (cleanup.get('picker_busy') is False and cleanup.get('switch_error_present') is False
                             if status['picker_status_observed'] else None)
    status['picker_available'] = (True if status['picker_idle'] and cleanup.get('restored') is True and
                                  (cleanup.get('verified_answer') or {}).get('answer')=='7' else
                                  False if status['picker_idle'] is False else None)
    return status


def _decision_file(root, result):
    d = result['decision']
    c = result['context_probe']
    state = result['final_status']
    lines = ['# Coding qualification', '', f"Coding: {result['disposition']}. First failure: {result['first_failure'] or 'none'}.",
             f"Short independent IQ3 coding jobs: **{d['iq3_permits']}**. One-permit model comparison: **{d['model']}**.",
             'Keep existing settings unless a change is explicitly approved; no global setting was changed.', '',
             '| Panel | Arm | Verified / valid (planned) | Files correct | Median warm seconds | Seconds / solve |',
             '|---|---|---:|---:|---:|---:|']
    def fmt(x):
        return 'unknown' if x is None else f'{x:.2f}'
    for phase,arms in d['summaries'].items():
        for a,m in arms.items():
            lines.append(f"| {phase} | {a} | {m['verified_solves']} / {m['valid_instances']} ({m['planned_instances']}) | "
                         f"{m['files_correct']} | {fmt(m['median_warm_s'])} | {fmt(m['seconds_per_verified_solve'])} |")
    if not d['comparisons']:
        for phase,pairs in d['observed_pairs'].items():
            if pairs:
                lines.append(f"\n{phase}, observed pairs only (not a qualification): `{json.dumps(pairs)}`.")
    for comparison,panels in d['comparisons'].items():
        for phase,p in panels.items():
            lines.append(f"\n{comparison} {phase}: paired warm seconds {json.dumps(p['pairs'])}; "
                         f"total relative change {p['relative_total_change']:+.1%}; "
                         f"instrumentation-sensitive: {p['instrumentation_sensitive']}.")
    heads = [b['resources'] for arms in d['summaries'].values() for m in arms.values() for b in m['batches']]
    if heads:
        lines += ['', f"Measured RAM available floor: {min(r['min_mem_available_bytes'] for r in heads)/(1<<30):.2f} GiB; "
                  f"free VRAM floor: {min(r['min_gpu_free_mib'] for r in heads)} MiB; "
                  f"peak rolling paging: {max(r['peak_rolling_paging_bytes'] for r in heads)} bytes; "
                  f"peak (not sustained) GPU utilization: {max(r['peak_gpu_utilization_pct'] for r in heads)}%."]
    lines += ['', 'B = stock SC4, C = IQ3 (both one writer permit); D = IQ3, up to three writer permits. '
              'IQ3 ran first: group order, warming and caches can affect time. Queue makespan is not single-request decode speed.',
              f"Practical workflow contrast: {(d['practical_workflow'] or {}).get('arms','unqualified')}; "
              f"faster measured queue completion: {(d['practical_workflow'] or {}).get('faster_queue_completion','unknown')}. "
              'This is not an engine-only test.',
              'Absent processing samples are unknown. Per-batch time to warm answer, task spans, check/queue time, '
              'worker CPU, memory/paging floors/peaks and observed slot IDs are in result.json. Peak GPU utilization is not sustained utilization.',
              '', f"Historical evidence: {result.get('historical_context')}. Live SC4 recipe binding: "
              f"{result['sc4_historical_binding']['status']}. Live serial near-boundary probe: {c['status']}.",
              'One retrieval does not qualify three simultaneous long contexts, universal truncation behavior, or 131072 input plus output tokens.',
              '', f"Final selection/cleanup: `{json.dumps(state)}`",
              f"Results: `{root/'result.json'}`. Detailed guard and checkpoint paths are recorded there."]
    if result['mode'] == 'loaded_accept_qualification':
        gate = result.get('gate') or {}
        lines += ['', f"Loaded IQ3 gate: {gate.get('status','not reached')}; verified solves {gate.get('verified_solves')}; "
                  f"D processing overlap {gate.get('D_processing_overlap')}; writer accept counts {gate.get('writer_accepts')}.",
                  f"Stock return independently verified: {result['return_verified']}. Permit recommendation applies only to independent short jobs.",
                  f"Campaign kernel deltas (swap pages in/out and OOM kills): {result['cleanup'].get('kernel_counter_deltas')}. "
                  'Per-cell guard log windows reject allocator failures and recovery; unavailable windows are not a measured zero.',
                  'Context measures one long request on the returned stock IQ3 only, not the staged revision or SC4.']
    tmp = root/'decision.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n'); tmp.replace(root/'decision.md')


def _recover_partial(root, rows, failure):
    for r in rows:
        if r['status']=='not_run':
            r['reason']=failure or 'not reached'
        elif r['status']=='invalid':
            path=root/r['phase']/r['arm']/str(r['seed'])/'verdicts.json'
            if path.is_file():
                r['partial_verdicts']=str(path.relative_to(root))


def context_check_run(root):
    import coding_cpu_context_worker as worker
    from coding_cpu_guard import Campaign, IQ
    signal.signal(signal.SIGTERM,_stop)
    parent = root.parent
    g = None
    result = dict(mode='iq3_context_check', status='unverified', passed=False, first_failure=None,
                  admission=None, measurement=None, cleanup=None)
    save(root/'result.json',result)
    try:
        preflight(root)
        authority = read_json(parent/'result.json')
        ctx = authority['context_probe']
        bound = authority['artifacts_sha256']['coding-result.json']
        require(digest(parent/'coding-result.json') == bound, 'changed sealed coding decision')
        result['coding_receipt']={'path':str(parent/'coding-result.json'),'sha256':bound}
        sealed = read_json(parent/'coding-result.json')
        from coding_cpu_loaded import MODE, returned
        loaded_accept = sealed['mode'] == MODE
        require(root == parent/'iq3-context' and ctx['path'] == str(root) and ctx['status']=='authorized'
                and sealed['mode'] in ('coding_qualification', MODE) and sealed['return_verified'] is True and
                not sealed['first_failure'] and sealed['audit']['verified'] is True,
                'separate context probe requires this parent’s verified IQ3 return')
        if loaded_accept:
            require(returned(sealed['admission'],sealed['cleanup']) and sealed['audit']['measured_batches']==15 and
                    sealed['gate']['passed'] is True and sealed['disposition']=='completed', 'incomplete loaded coding qualification')
        require(all(digest(parent/k) == sha for k,sha in sealed['artifacts_sha256'].items()), 'changed sealed parent artifact')
        result['frozen_inputs']={'path':str(parent/'freeze.json'),'sha256':sealed['artifacts_sha256']['freeze.json']}
        check_freeze(parent, after_return=True)
        expected = clean_entry(sealed['admission'], sealed['cleanup'], switched=True)
        require(expected and expected == ctx['expected_entry'], 'parent return identity not bound')
        report = read_json(parent/'context-evidence.json')
        require(report['iq3']['status']=='historical_verified', 'unverified seed-17 generator provenance')
        os.environ['QUALITY_CAMPAIGN_ID']='ctx'+secrets.token_hex(10)
        g = Campaign(root,initial_preset=IQ,allow_switch=False)
        g.expected_entry = expected
        g.revision_check = loaded_accept
        if loaded_accept:
            g.stock_argv = sealed['cleanup']['revision']['native']['argv_sha256']
        result['admission']=g.admit()
        save(root/'result.json',result)
        result['measurement']=worker.measure(root,g,report)
    except (Exception,KeyboardInterrupt) as exc:
        result['first_failure']=f'{type(exc).__name__}: {exc}'
        if isinstance(exc,(InterruptedError,KeyboardInterrupt)) and g is not None:
            from coding_cpu_guard import GuardError
            g._fail(GuardError('context probe interrupted'))
        save(root/'result.json',result)
    finally:
        result['cleanup']=_cleanup(g)
    m = result['measurement']
    verified = clean_entry(result['admission'],result['cleanup'],switched=False)
    result['audit']=audit(root,[{'status':'measured','guard':m['guard'],'selection':m['selection']}] if m else [],result['cleanup'])
    if not result['first_failure']:
        if (not verified or not result['audit'].get('verified') or result['audit']['measured_batches']!=1
                or result['audit']['switch_targets']):
            result['first_failure']=result['cleanup'].get('reason') or result['audit'].get('reason') or 'unverified probe cleanup'
        elif m and m['passed'] is True:
            result.update(status='passed',passed=True)
        else:
            retrieval = (m or {}).get('retrieval',{})
            result.update(status='failed' if retrieval.get('status')=='failed' else 'unverified',
                          first_failure=retrieval.get('reason') or 'retrieval did not pass')
    result['final_status']=actual_status(result['cleanup'])
    save(root/'result.json',result)
    return int(not result['passed'])


def _run_context(root, result, deadline):
    path = root/'iq3-context'
    require(deadline-time.monotonic() > 600, 'insufficient remaining time for serial probe')
    result['context_probe']=dict(status='authorized',path=str(path),
        expected_entry=clean_entry(result['admission'],result['cleanup'],switched=True))
    save(root/'result.json',result)
    proc = subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--run','--iq3-context-check',
                             '--output-dir',str(path)], stdin=subprocess.DEVNULL)
    try:
        rc = proc.wait(timeout=min(1200,deadline-time.monotonic()))
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=120)
    child = read_json(path/'result.json')
    require(child['mode']=='iq3_context_check' and type(child['passed']) is bool and
            rc == int(not child['passed']), 'child status and exit code disagree')
    m = child['measurement'] or {}
    result['context_probe']=dict(status=child['status'],path=str(path/'result.json'),
        sha256=digest(path/'result.json'), first_failure=child['first_failure'],
        retrieval=m.get('retrieval'), resources=m.get('guard',{}).get('resources'),
        measured_generations=m.get('guard',{}).get('actual_primary_requests'),
        preparation_to_verdict_s=m.get('preparation_to_verdict_s'), cleanup=child['cleanup'])
    result['final_status']=child['final_status']


def qualification(root, *, loaded_accept=False):
    from coding_cpu_guard import ACCEPT, Campaign, IQ, SC, GuardError
    import coding_cpu_loaded as loaded
    from coding_cpu_audit import reconcile
    import coding_cpu_context as context
    rows=[cell(a,s,t,phase) for phase,a,s,t in score.qualification_design()]
    os.environ['QUALITY_CAMPAIGN_ID']='qual'+secrets.token_hex(10)
    design=dict(mode=loaded.MODE if loaded_accept else 'coding_qualification',ordered_cells=rows, check_unit_prefix=os.environ['QUALITY_CAMPAIGN_ID'],
                configured_gpu_permits={'B':1,'C':1,'D':3},check_permits=2,context_probe='separate serial retrieval after return')
    if loaded_accept:
        design['gate'] = loaded.GATE
    save(root/'design.json',design)
    result=dict(mode=design['mode'], screen=[r for r in rows if r['phase']=='screen'],
                holdout=[r for r in rows if r['phase']=='holdout'], admission=None, cleanup=None,
                disposition='preflight',first_failure=None, context_probe={'status':'not_started'},
                intended_return=IQ, artifacts_sha256={'design.json':digest(root/'design.json')},
                sc4_historical_binding={'status':'not_measured'}, configured_gpu_permits=design['configured_gpu_permits'])
    if loaded_accept:
        result['gate'] = {'status':'not_started'}
    save(root/'result.json',result)
    signal.signal(signal.SIGTERM,_stop)
    signal.signal(signal.SIGALRM,_stop)
    # The outer watchdog leaves a further 120s after SIGTERM. Stop dispatch
    # before that signal, with budget for guarded cleanup and reporting.
    deadline=time.monotonic()+3*3600-180
    signal.alarm(3*3600-180)
    g = first_sc = first_iq = current = None
    negative = False

    def checkpoint(prefix_bytes):
        require(all(digest(root/k)==sha for k,sha in result['artifacts_sha256'].items()), 'sealed input or verdict changed')
        check_freeze(root)
        design_on_disk = read_json(root/'design.json')
        require(design_on_disk['gate']==loaded.GATE and all(
                all(planned[k]==actual[k] for k in ('phase','arm','seed','tags')) and tuple(planned['tasks'])==tuple(actual['tasks'])
                for planned,actual in zip(design_on_disk['ordered_cells'],rows, strict=True)),
                'preregistered gate, task identities or queue order differ')
        prefix = read_json(root/'gate-cells.json')
        require(prefix == json.loads(json.dumps(rows[:2],allow_nan=False)), 'sealed gate cells changed')
        evidence = reconcile(root, prefix, None, prefix_bytes=prefix_bytes)
        require(evidence['verified'], evidence.get('reason') or 'unverified gate checkpoint')
        return dict(**loaded.gate(prefix, admission), audit=evidence, cells_sha256=result['artifacts_sha256']['gate-cells.json'],
                    design_sha256=result['artifacts_sha256']['design.json'], freeze_sha256=result['artifacts_sha256']['freeze.json'],
                    verdicts_sha256={r['verdicts_path']:result['artifacts_sha256'][r['verdicts_path']] for r in rows[:2]})

    def verify_checkpoint():
        sealed = read_json(root/'gate-checkpoint.json')
        require(sealed['passed'] is True and checkpoint(sealed['audit']['guard_prefix_bytes'])==sealed,
                'gate checkpoint changed or not passing')
    try:
        require(len(rows)==15 and len({tag for r in rows for tag in r['tags'].values()})==39,
                'preregistered cells or episode identities are not unique')
        report=context.historical_evidence()
        save(root/'context-evidence.json',report)
        result['historical_context']={k:report[k]['status'] for k in ('iq3','sc4')}
        result['artifacts_sha256']['context-evidence.json']=digest(root/'context-evidence.json')
        preflight(root)
        freeze(root,qualification=True,loaded_accept=loaded_accept)
        result['artifacts_sha256']['freeze.json']=digest(root/'freeze.json')
        check_freeze(root)
        save(root/'result.json',result)
        g=Campaign(root,initial_preset=IQ,allow_switch=True,qualification=True,loaded_accept=loaded_accept)
        admission=result['admission']=g.admit()
        result['disposition']='measuring'
        save(root/'result.json',result)
        for index,current in enumerate(rows):
            if loaded_accept and index == 2:
                verify_checkpoint()
            if current['arm']=='B' and first_sc is None:
                try:
                    require(all(r['status']=='measured' for r in rows if r['arm'] in ('C','D')), 'incomplete IQ3 panel')
                    require(all(digest(root/k)==sha for k,sha in result['artifacts_sha256'].items()),
                            'checkpoint, frozen manifest or IQ3 verdict file changed')
                    check_freeze(root)
                    if loaded_accept:
                        verify_checkpoint()
                        iq_rows = [r for r in rows if r['arm'] in ('C','D')]
                        seal(root/'iq-panel.json',dict(complete=True, generation=first_iq['generation'],
                             gate_sha256=result['artifacts_sha256']['gate-checkpoint.json'],
                             verdicts_sha256={r['verdicts_path']:result['artifacts_sha256'][r['verdicts_path']] for r in iq_rows}))
                        result['artifacts_sha256']['iq-panel.json'] = digest(root/'iq-panel.json')
                    g.authorize_comparison()
                except (Exception,KeyboardInterrupt) as exc:
                    g._fail(GuardError('outbound comparison authority not established: '+str(exc)))
                    raise
            measure(root,g,current)
            try:
                _pinned_cell(current,admission,first_sc,loaded_accept=loaded_accept,first_iq=first_iq)
                path,checksum=seal_verdicts(root,current)
                result['artifacts_sha256'][path]=checksum
                if loaded_accept and current['arm'] in ('C','D') and first_iq is None:
                    first_iq=current['selection']
            except Exception as exc:
                g._fail(GuardError('invalid measured receipt: '+str(exc)))
                raise
            if current['arm']=='B' and first_sc is None:
                first_sc=current['selection']
                result['sc4_historical_binding']=context.bind_sc4(report,first_sc['warm']['model'],first_sc['metadata'])
            if loaded_accept and index == 1:
                from coding_cpu_loaded_deploy import seal
                seal(root/'gate-cells.json',rows[:2])
                result['artifacts_sha256']['gate-cells.json'] = digest(root/'gate-cells.json')
                with g.mu:
                    length = (root/'guard.jsonl').stat().st_size
                cp = checkpoint(length)
                seal(root/'gate-checkpoint.json',cp)
                result['artifacts_sha256']['gate-checkpoint.json'] = digest(root/'gate-checkpoint.json')
                negative = not cp['passed']
                result['gate'] = dict(cp, status='measured_negative' if negative else 'passed')
                if negative:
                    losses = [(r['arm'], t, j.get('failure')) for r in rows[:2] for t,j in r['jobs'].items()
                              if not (j['passed'] and j['files_correct'])]
                    result['first_failure'] = (f'C17/D17 file or behavior loss: {losses}' if losses
                                               else 'D17 lacks observed processing overlap in measured writer spans')
                    current=None
                    break
            save(root/'result.json',result)
            current=None
    except (Exception,KeyboardInterrupt) as exc:
        failure=f'{type(exc).__name__}: {exc}'
        if current:
            failure=current.get('operation_failure',failure)
            current.update(status='invalid',reason=failure)
        result['first_failure']=failure
        if loaded_accept and result['gate']['status']=='not_started':
            result['gate'] = dict(status='invalid_or_incomplete', reason=failure)
        if isinstance(exc,(InterruptedError,KeyboardInterrupt)) and g is not None:
            g._fail(GuardError('qualification interrupted'))
        _recover_partial(root,rows,failure)
        save(root/'result.json',result)
    finally:
        if loaded_accept:
            signal.alarm(240)  # separate bounded return budget; never restart dispatch
        result['cleanup']=_cleanup(g)
        if loaded_accept:
            signal.alarm(0)
    _recover_partial(root,rows,result['first_failure'])
    cleanup=result['cleanup']
    result['audit']=audit(root,rows,cleanup)
    pin=clean_entry(result['admission'],cleanup,switched=True)
    if result['audit'].get('guard_sha256'):
        result['artifacts_sha256']['guard.jsonl']=result['audit']['guard_sha256']
    targets = ([SC,IQ],) if not loaded_accept else ([ACCEPT,IQ],[ACCEPT,SC,IQ])
    identity_verified = bool(pin) and (not loaded_accept or loaded.returned(result['admission'],cleanup))
    result['return_verified']=(identity_verified and result['audit'].get('verified') is True and
                               result['audit']['switch_targets'] in targets)
    if loaded_accept:
        result['stock_identity_verified'] = identity_verified
    if not result['first_failure']:
        try:
            require(result['audit']['measured_batches']==15 and
                    all(digest(root/k)==sha for k,sha in result['artifacts_sha256'].items()),
                    'incomplete or altered sealed result inventory')
        except (ValueError,OSError,KeyError) as exc:
            result['first_failure']=str(exc)
    if loaded_accept and not result['first_failure'] and result['return_verified']:
        try:
            check_freeze(root,after_return=True)
        except (Exception,KeyboardInterrupt) as exc:
            result['first_failure'] = f'final frozen-input validation: {type(exc).__name__}: {exc}'
    if not result['first_failure'] and not result['return_verified']:
        result['first_failure']=cleanup.get('reason') or result['audit'].get('reason') or 'return identity unverified'
    result['disposition']=disposition(g,result['first_failure'])
    if loaded_accept and result['first_failure'] and g is not None and g.admitted and not negative:
        why = (g.first_error or result['first_failure']).lower()
        if any(s in why for s in ('unexpected gpu compute','outside allowed role','unrelated active engine',
                                  'generation changed','router drift','generation drift','generation or gpu ownership lost',
                                  'unaccounted backend requests','processing slots outside','scheduler load exceeds')):
            result['disposition']='ownership_loss'
        elif result['disposition'] in ('guard_invalid','campaign_invalid'):
            result['disposition']='invalid_evidence'
    if negative and result['return_verified']:
        result['disposition']='measured_gate_negative'
    result['decision']=score.qualification(result['screen'],result['holdout'],result['return_verified'] and not result['first_failure'],
                                          loaded_accept=loaded_accept)
    if loaded_accept:
        result['recommendation'] = ('three_permits' if result['decision']['iq3_permits']=='three_permits' else 'retain_one_permit')
        if negative:
            result['decision']['iq3_permits'] = 'one_permit' if result['return_verified'] else 'inconclusive'
    result['final_status']=actual_status(cleanup)
    result['coding_first_failure']=result['first_failure']
    result['context_probe']={'status':'skipped','reason':result['first_failure'] or 'historical seed-17 provenance unverified'}
    if not result['first_failure'] and result['historical_context']['iq3']=='historical_verified':
        result['context_probe']={'status':'pending_after_verified_return'}
    save(root/'coding-result.json',result)
    result['artifacts_sha256']['coding-result.json']=digest(root/'coding-result.json')
    save(root/'result.json',result); _decision_file(root,result)
    if not result['first_failure'] and result['historical_context']['iq3']=='historical_verified':
        try:
            _run_context(root,result,deadline)
        except (Exception,KeyboardInterrupt) as exc:
            path=root/'iq3-context/result.json'
            result['context_probe']={'status':'unverified','path':str(path),'reason':f'{type(exc).__name__}: {exc}'}
            if path.is_file():
                child=read_json(path)
                result['context_probe']['sha256']=digest(path)
                if child.get('cleanup'):
                    result['final_status']=actual_status(child['cleanup'])
            else:
                result['final_status']=actual_status({})  # last coding return is not a post-probe observation
    signal.alarm(0)
    if not result['first_failure'] and result['context_probe']['status']!='passed':
        result['first_failure']='context: '+(result['context_probe'].get('first_failure') or
                                             result['context_probe'].get('reason') or 'serial retrieval not verified')
    save(root/'result.json',result); _decision_file(root,result)
    print(json.dumps({'result':str(root/'result.json'),'coding':result['disposition'],'context':result['context_probe']['status'],
                      'final':result['final_status']},default=str),flush=True)
    if negative and result['return_verified']:
        return 0
    return int(bool(result['first_failure']) or result['context_probe']['status']!='passed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-check',action='store_true'); group.add_argument('--run',action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--iq3-slots',action='store_true',help='compare one versus three permits on the selected IQ3 generation; never switch')
    modes.add_argument('--coding-qualification',action='store_true',help='run the predeclared matched coding and context qualification')
    modes.add_argument('--loaded-accept-qualification',action='store_true',help='qualify staged backend accepts, gated coding panel and returned stock context')
    modes.add_argument('--iq3-context-check',action='store_true',help='consume the verified return receipt in a fresh qualification child directory')
    parser.add_argument('--output-dir',type=Path); args=parser.parse_args()
    if args.run != (args.output_dir is not None):
        parser.error('--run requires --output-dir; --self-check takes no output directory')
    if (args.iq3_slots or args.coding_qualification or args.loaded_accept_qualification or args.iq3_context_check) and not args.run:
        parser.error('measurement modes require --run --output-dir')
    os.umask(0o077)
    if args.self_check:
        import coding_cpu_episode as engine
        with tempfile.TemporaryDirectory(prefix='coding-cpu-offline-') as directory:
            engine.self_check(Path(directory))
        schedule.self_check(); score.self_check()
        from coding_cpu_socket_check import socket_self_check
        from coding_cpu_fixed_check import fixed_self_check
        from coding_cpu_emitter_check import emitter_self_check
        from coding_cpu_receiver_check import receiver_self_check
        socket_self_check(); fixed_self_check(); emitter_self_check(); receiver_self_check()
        from coding_cpu_transition import self_check as transition_check
        from coding_cpu_context import self_check as context_check
        from coding_cpu_qualification_check import self_check as qualification_check
        from coding_cpu_destroy_check import self_check as destroy_check
        from coding_cpu_accept_emit_check import self_check as accept_emit_check
        from coding_cpu_accept_check import self_check as accept_join_check
        accept_emit_check(); accept_join_check()
        destroy_check()
        transition_check(); context_check(); qualification_check()
        from coding_cpu_loaded_check import self_check as loaded_check
        loaded_check()
        print('PASS: fixture, workspace, receipts, router socket evidence, identity, dispatch and decision contracts')
        return 0
    if args.loaded_accept_qualification:
        return qualification(fresh(args.output_dir),loaded_accept=True)
    if args.coding_qualification:
        return qualification(fresh(args.output_dir))
    if args.iq3_context_check:
        return context_check_run(fresh(args.output_dir))
    return campaign(fresh(args.output_dir), iq3_slots=args.iq3_slots)


if __name__=='__main__':
    raise SystemExit(main())
