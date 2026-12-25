#!/usr/bin/env python3
"""One stock deterministic worker, seven warm batches, no changes to the deployment."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import signal

import deep256_host as h
from deep256_host import guard, need, now, record, save
import deep256_panel as panel
import deep256_productivity as prod
import deep256_repairs as repairs
import deep256_extra_repairs as extra
import deep256_retry as retry
import deep256_retry_manifest as pins
import deep256_retry_stats as stats
import deep256_traces as traces
import run_deep256 as runner
import run_deep256_repairs as base

SECONDS = 1800


def measure(run, work, cfg, binary_hash, fixtures, tasks, deadline):
    arm = work/'stock'
    arm.mkdir()
    save(arm/'config.json', dict(cfg=cfg, fixtures=fixtures.digest))
    record(run, 'launch', arm='stock')
    batches = []
    with h.private_trial(arm, cfg, binary_hash) as (mon, key, startup):
        save(arm/'warmup.json', dict(startup_s=startup, warmup_s=runner.warm(mon, key)))

        def chat(body):
            base.budget(deadline)
            row = mon.chat(key, body)
            runner.append_sample(arm, row)
            return row

        request, coding = prod.warm_requests(chat, fixtures)
        save(arm/'coding.json', coding)
        grade = partial(repairs.grade, expanded=True)
        extended = {s.name for s in extra.SPECS}
        for i, mode in enumerate(retry.ORDER, 1):
            label = f'{i:03}-{mode}'
            record(run, 'batch', arm=label)
            rows = []
            for task in tasks:
                try:
                    row = prod.repair(task, mode, request, grade, writer_cap=1536 if task.name in extended else 768,
                                      feedback=None if mode == 'direct' else retry.feedback)
                except panel.Invalid:
                    record(run, 'rejected', arm=label, task=task.name)
                    raise
                rows.append(row)
            batch = dict(mode=mode, rows=rows, summary=prod.summary(rows))
            save(arm/(label+'.json'), batch)
            batches.append(batch)
            retry.validate(batches)
            record(run, 'measured', arm=label, summary=batch['summary'])
        base.budget(deadline)
    need(traces.released(arm), 'missing release evidence')
    result = runner.safe_result(dict(observation=runner.observe(arm)), mon, startup)
    save(arm/'result.json', result)
    need(result['safety_ok'] and 'deterministic mode ON' in (arm/'engine.log').read_text(errors='replace'),
         'unsafe or non-deterministic launch')
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--execute', action='store_true', help='take exclusive GPU lease after sealed preflight')
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run
    need(run == run.resolve(strict=True) and run.parent == h.D and run.name.startswith('epoch18-')
         and run.stat().st_uid == os.getuid() and run.stat().st_mode & 0o777 == 0o700, 'private epoch directory')
    parent, fixtures = pins.frozen(run, prepare=not args.execute)
    cfg = runner.changed(parent['cfg'], 'STRATA_DETERMINISTIC', '1')
    exe = cfg['exe']
    binary_hash = parent['files'][exe]['sha256']
    need(guard.sha(Path(exe)) == binary_hash and cfg['extra_env'] == {'STRATA_DETERMINISTIC':'1'}, 'recipe drift')
    tasks = repairs.tasks(expanded=True)
    need(len(tasks) == len({t.name for t in tasks}) == 16 and {t.name for t in tasks} == retry.HINTS.keys(),
         'incomplete task or diagnostic set')
    sources = [Path(__file__), *(Path(m.__file__) for m in (pins, base, prod, retry, stats, extra, repairs, runner, h, traces, panel))]
    manifest = dict(order=list(retry.ORDER), cfg=cfg, seed=panel.panel.SEED, seconds=SECONDS,
                    sources={p.name: guard.sha(p) for p in sources}, binary=binary_hash,
                    fixtures=fixtures.digest, parent=runner.digest(parent), repairs=repairs.preflight(expanded=True))
    pins.verify_workload(manifest)
    if not args.execute:
        save(run/'plan.json', manifest)
        print('Prepared:', runner.digest(manifest))
        return
    need(runner.digest(manifest) == runner.digest(guard.load(run/'plan.json')), 'preflight or artifact drift')
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: h.cancelled.set())
    work = run/'comparison'
    work.mkdir()  # A partial run must not silently acquire a new window.
    deadline = now()+SECONDS
    base.budget(deadline)
    with h.window(run, work):
        batches = measure(run, work, cfg, binary_hash, fixtures, tasks, deadline)
    with guard.locks():
        row, owner = h.admit()
        need(owner == guard.load(work/'restored.json'), 'recovery drift')
        h.attest(row, parent['cfg'], binary_hash)
    elapsed = SECONDS-(deadline-now())
    decision = dict(comparisons=retry.decide(batches), restored=True, elapsed_s=elapsed, deployment=False)
    save(run/'decision.json', decision)
    print(json.dumps(decision, sort_keys=True))


if __name__ == '__main__':
    main()
