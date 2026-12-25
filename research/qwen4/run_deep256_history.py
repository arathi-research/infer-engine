#!/usr/bin/env python3
"""Reconstruct two epoch 18 probes with the same preceding requests in different orders."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import signal

import deep256_host as h
from deep256_host import guard, need, now, record, save
import deep256_history as history
import deep256_split as split
import deep256_panel as p
import deep256_productivity as prod
import deep256_repairs as repairs
import deep256_repeat as repeat
import deep256_retry as retry
import deep256_traces as traces
import run_deep256 as runner
import run_deep256_repeat as prior
from run_deep256_repairs import budget

SECONDS = 1800
BATCH_HASHES = (
    '74fd3d4b9bc91ab48d4479842b78f93e9702b9b6466755e810379fff44534aaf',
    prior.INPUTS['comparison/stock/002-targeted.json'],
    '20600d4ec2028bd5ce703f6f16fe4d71bce46a91580925926c1d352bbd3473a5',
    '6fb73858ee9008cacac03e0f0d52d1848f52b14f541d95dc78c3f67f9e9edeef',
    'e9bb39655fb04bad3aa025279cfd5e6a46575af95877815770e3dd5eecf243a6',
    prior.INPUTS['comparison/stock/006-targeted.json'],
)


def freeze():
    base = prior.required_path('DEEP256_HISTORY_PLAN')
    need(guard.sha(base)=='3760901643659fdcb2d825f9e81faf9160d70a1171d233ef5b1ab505e67c40ce','parent changed')
    old, live, fixtures = prior.freeze()
    need(old == guard.load(base), 'prior sources or settings changed')
    tasks = repairs.tasks(expanded=True)
    refs = {}
    for i, digest in enumerate(BATCH_HASHES,1):
        path = prior.stock_path()/f'{i:03}-{retry.ORDER[i-1]}.json'
        need(guard.sha(path)==digest, 'batch changed')
        rows = guard.load(path)['rows']
        need([r['name'] for r in rows] == [t.name for t in tasks], 'task order drift')
        refs[i] = rows
    need(tasks[-1].name==history.TARGET and len(tasks)==16, 'wrong history target')
    sources = {f.name:guard.sha(f) for f in (Path(__file__),Path(history.__file__))}
    plan = dict(previous=runner.digest(old), batches=BATCH_HASHES, sources=sources, seconds=SECONDS,
                order=history.ORDERS, binary=old['binary'], fixtures=fixtures.digest, cfg=old['configs']['A1'],
                trace='STRATA_SPEC_TRACE', delimiter=history.TARGET)
    return plan, live, fixtures, tasks, refs


def play(run, arm, order, chat, fixtures, tasks, refs, visible):
    telemetry = []
    def capture(body):
        row = chat(body)
        t = row['timings']
        telemetry.append(dict(n=row['prompt_tokens'], out=row['completion_tokens'], cached=row['cached_tokens'],
                              accepted=t['draft_n_accepted'], offered=t['draft_n'], wall_s=row['wall_s'],
                              tps=row['wall_decode_tps'], role='setup'))
        return row

    ask, coding = prod.warm_requests(capture,fixtures)
    seed = guard.load(prior.stock_path()/'coding.json')
    need(coding['fingerprints']==seed['fingerprints'], 'seed or continuation output drift')
    for got, expected in zip(coding['samples'],seed['samples'],strict=True):
        need(all(got[k]==expected[k] for k in ('prompt_sha256','prompt_tokens','cached_tokens','completion_tokens')),
             'coding history mismatch')
    save(arm/'coding.json',coding)
    grade = partial(repairs.grade,expanded=True)
    probes = []
    for batch in order:
        mode = retry.ORDER[batch-1]
        results = []
        for task, reference in zip(tasks,refs[batch],strict=True):
            target = task.name==history.TARGET and mode=='targeted'
            calls = reference['calls']
            step = 0

            def request(role, prompt, cap):
                nonlocal step
                expected = calls[step]
                need((role,p.digest(prompt),cap)==(expected['role'],expected['prompt'],expected['cap']),
                     'request changed before submission')
                answer, call = ask(role,prompt,cap)
                probe = target and role=='retry'
                history.match(call,expected,probe)
                step += 1
                row = telemetry[-1]
                row.update(role=role, batch=batch, task=task.name)
                if probe:
                    need(row['tps'] and call['prompt']==refs[2][-1]['calls'][-1]['prompt'], 'invalid probe')
                    row.update(answer=call['answer'], end=call['end'], prompt=call['prompt'])
                    visible.append(fixtures.tok.encode(answer,parse_special=True))
                    probes.append(row)
                return answer,call

            result = prod.repair(task,mode,request,grade,writer_cap=calls[0]['cap'],
                                 feedback=None if mode=='direct' else retry.feedback)
            need(step==len(calls), 'different request path')
            for i,(v,ref) in enumerate(zip(result['checks'],reference['checks'],strict=True)):
                if target and i==1:
                    probes[-1].update(ok=v['ok'],reason=v['reason'])
                else:
                    need((v['ok'],v['reason'])==(ref['ok'],ref['reason']), 'different checker outcome')
            results.append(result)
        summary = prod.summary(results)
        save(arm/f'{batch:03}-{mode}.json',dict(rows=results,summary=summary))
        record(run,'batch',arm=arm.name,batch=batch,summary=summary)
    need(len(telemetry)==119 and len(probes)==2, 'missing replay calls')
    # Delimit the second target in the buffered native trace, outside the measured block.
    _, tail = ask('writer',tasks[-1].prompt,refs[1][-1]['calls'][0]['cap'])
    history.match(tail,refs[1][-1]['calls'][0])
    telemetry[-1]['role']='delimiter'
    return probes,telemetry


def measure(run, work, name, plan, fixtures, tasks, refs, deadline, visible, prefixes):
    budget(deadline)
    arm = work/name
    arm.mkdir()
    trace = arm/'spec.tmp'
    cfg = runner.changed(plan['cfg'],plan['trace'],str(trace))
    save(arm/'config.json',dict(cfg=cfg,fixtures=fixtures.digest))
    h.coord.set_gpu_state('running',name,run.name,'deep256')
    record(run,'launch',arm=name)
    try:
        with h.private_trial(arm,cfg,plan['binary']) as (mon,key,startup):
            save(arm/'warmup.json',dict(startup_s=startup,warmup_s=runner.warm(mon,key)))
            def chat(body):
                budget(deadline)
                row = mon.chat(key,body)
                runner.append_sample(arm,row)
                return row
            probes,rows = play(run,arm,plan['order'][name],chat,fixtures,tasks,refs,visible)
            budget(deadline)
        need(traces.released(arm),'release evidence missing')
        log = (arm/'engine.log').read_text(errors='replace')
        need('deterministic mode ON' in log, 'deterministic routing missing')
        repeat.attribute(log,rows[2:],lookup=True)  # warmup, cold seed and tune-0 precede these rows
        with trace.open() as stream:
            schedules = history.schedules(stream,probes)
        for probe,schedule in zip(probes,schedules,strict=True):
            probe['schedule'] = schedule
        if prefixes is not None:
            path = prior.required_path('DEEP256_HISTORY_BASELINE')/'comparison'/name/'result.json'
            need(guard.sha(path)==plan['baseline'][name], 'baseline changed')
            with trace.open() as stream:
                prefixes[name] = split.prefix(stream,probes,guard.load(path)['probes'])
    finally:
        trace.unlink(missing_ok=True)  # native trace includes reversible token columns
    result = runner.safe_result(dict(probes=probes,log_sha256=guard.sha(arm/'engine.log')),mon,startup)
    save(arm/'result.json',result)
    need(result['safety_ok'],'unsafe trial')
    record(run,'measured',arm=name,outputs=[r['out'] for r in probes])
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--split',action='store_true',help='epoch 24: match epoch 22 and isolate the first disagreement')
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run
    epoch = 'epoch24-' if args.split else 'epoch22-'
    need(run == run.resolve(strict=True) and run.parent == h.D and run.name.startswith(epoch)
         and run.stat().st_uid == os.getuid() and run.stat().st_mode & 0o777 == 0o700, 'private epoch directory')
    plan,live,fixtures,tasks,refs = freeze()
    prefixes = {} if args.split else None
    if args.split:
        plan['sources']['deep256_split.py'] = guard.sha(Path(split.__file__))
        plan['baseline'] = dict(A1='b2a6d83e9be67ed5f661d02fd0cd34d6fcbef4ea8aa7c8c41cead05f00f5c723',
                                B='72cd7ec43f8c9f8b198067253b5308069db96cecda116e1220e4bcb5ea96caa2',
                                A2='c3e5445ddb506dfe7059c39feef196723640f64a6964ee8dcfa7bf3171f3b7db')
        for name,digest in plan['baseline'].items():
            path = prior.required_path('DEEP256_HISTORY_BASELINE')/'comparison'/name/'result.json'
            need(guard.sha(path)==digest,'baseline drift')
    if not args.execute:
        save(run/'plan.json',plan)
        print('Prepared:',runner.digest(plan))
        return
    need(runner.digest(plan)==runner.digest(guard.load(run/'plan.json')), 'plan drift')
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,lambda *_: h.cancelled.set())
    work = run/'comparison'
    work.mkdir()
    deadline = now()+SECONDS
    budget(deadline)
    visible = {name:[] for name in history.ORDERS}
    with h.window(run,work):
        arms = {name:measure(run,work,name,plan,fixtures,tasks,refs,deadline,visible[name],prefixes)
                for name in history.ORDERS}
    with guard.locks():
        row,owner = h.admit()
        need(owner==guard.load(work/'restored.json'),'recovery drift')
        h.attest(row,live,plan['binary'])
    decision = history.decide(arms)
    if args.split:
        decision['split'] = split.decision(prefixes)
    decision.update(restored=True,deployment=False,elapsed_s=SECONDS-(deadline-now()),
                    visible_first_within={name:repeat.first_difference(*pair) for name,pair in visible.items()},
                    visible_first_late=repeat.first_difference(visible['A1'][1],visible['B'][1]))
    save(run/'decision.json',decision)
    print(json.dumps(decision,sort_keys=True))


if __name__ == '__main__':
    main()
