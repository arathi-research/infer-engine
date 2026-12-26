#!/usr/bin/env python3
"""One exclusive SM86 unpack screen followed by stock/native AVX/stock coding trials."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess

import deep256_host as h
from deep256_host import guard, need, now, record, save
import deep256_iq4_gate as gate
import deep256_prefix_repairs as workload
import deep256_repairs as repairs
import deep256_traces as traces
import run_deep256 as runner
import run_deep256_prefix as prefix
from run_deep256_repairs import budget


def freeze(run):
    # Reuse the sealed model, tokenizer, sandbox controls and fixture hashes.
    plan, fixtures = prefix.freeze('epoch59')
    native = guard.load(run/'native/build.json')
    device = guard.load(run/'device/build.json')
    need(native['outputs']['baseline'] == plan['binary'] != native['outputs']['strata'] and
         native['native_gu_rows_sha256'].keys() == {'avx2_t1', 'avx2_t4', 'vnni_t1', 'vnni_t4'} and
         device['host_validation']['stock_and_candidate_exact_vs_scalar'] is True, 'build parity')
    files = [run/'native/strata', run/'native/build.json', run/'device/unpack', run/'device/build.json']
    for path in files:
        need(path.resolve(strict=True) == path and path.stat().st_uid == os.getuid(), 'artifact ownership')
    hashes = {str(f.relative_to(run)): guard.sha(f) for f in files}
    need(hashes['native/strata'] == native['outputs']['strata'] and
         hashes['device/unpack'] == device['unpack_sha256'], 'artifact hash drift')
    for path in (Path(__file__), Path(gate.__file__)):
        plan['sources'][path.name] = guard.sha(path)
    cfg = runner.changed(plan['cfg'], 'expert-cache', '9000')
    cfg = runner.changed(cfg, 'adapt-swaps', '0')
    cfg = runner.changed(cfg, 'STRATA_DECODE_TIMING', '1')
    plan.update(artifacts=hashes, control=cfg, candidate=runner.changed(cfg, 'exe', str(run/'native/strata')),
                tasks=[task.name for task in repairs.tasks()])
    return plan, fixtures


def probe(run, work, plan, deadline):
    budget(deadline)
    binary = run/'device/unpack'
    need(guard.sha(binary) == plan['artifacts']['device/unpack'], 'device executable drift')
    h.hr.assert_switch_lease(h.rt, retained=True)
    h.unowned(h.rt)
    h.clients()
    record(run, 'probe', arm='sm86')
    before = h.rt.memory_sample()
    need(before['mem_available_bytes'] >= 9 << 30 and before['gpu_free_mib'] >= 4096, 'device probe floor')
    command = ['systemd-run', '--user', '--quiet', '--collect', '--wait', '--pipe', '--working-directory='+str(work),
               '-p', 'RuntimeMaxSec=30', '-p', 'MemoryMax=1G', '-p', 'MemorySwapMax=0', '-p', 'LimitCORE=0',
               '-p', 'UMask=0077', '-p', 'KillMode=control-group', '/usr/bin/env', '-i', 'HOME='+str(work),
               'PATH=/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES=0', 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
               'LD_LIBRARY_PATH='+':'.join(plan['cfg']['lib_dirs']), binary]
    with (work/'device.log').open('x') as log:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log)
    h.unowned(h.rt)
    h.clients()
    after = h.rt.memory_sample()
    need(after['mem_available_bytes'] >= 8 << 30 and after['gpu_free_mib'] >= 1536 and
         all(before[k] == after[k] for k in h.picker_paging.COUNTERS), 'unsafe device probe')
    need(result.returncode == 0, 'SM86 gate failed; see device.log')
    data = json.loads(result.stdout)
    decision = gate.device(data)
    save(work/'device.json', dict(raw=data, decision=decision, before=before, after=after))
    record(run, 'device-measured', arm='sm86', **decision)
    return decision


def measure(run, work, name, plan, fixtures, deadline):
    budget(deadline)
    arm = work/name
    arm.mkdir()
    cfg = plan['candidate' if name == 'B' else 'control']
    sha = plan['artifacts']['native/strata'] if name == 'B' else plan['binary']
    need(guard.sha(Path(cfg['exe'])) == sha, 'worker binary changed')
    save(arm/'config.json', dict(cfg=cfg, fixtures=fixtures.digest))
    h.coord.set_gpu_state('running', name, run.name, 'deep256')
    record(run, 'launch', arm=name)
    tasks = repairs.tasks()
    calls, rates = [], []
    with h.private_trial(arm, cfg, sha) as (mon, key, startup):
        save(arm/'warmup.json', dict(startup_s=startup, warmup_s=runner.warm(mon, key)))

        def chat(body):
            budget(deadline)
            need(mon.paging.peak == 0, 'observed paging')
            row = mon.chat(key, body)
            runner.append_sample(arm, row)
            rates.append(row['timings']['prompt_per_second'])
            return row

        request = workload.requests(chat, fixtures, tasks, pin=False)
        for task in tasks:
            text, call = request('writer', task.prompt, workload._CAP)
            verdict = repairs.grade(task, text)
            rate = rates[-1]
            need(math.isfinite(rate) and rate > 0, 'invalid prompt throughput')
            calls.append(dict(call, name=task.name, ok=verdict['ok'], prompt_tps=rate))
        budget(deadline)
    need(traces.released(arm) and mon.paging.peak == 0, 'unsafe release')
    log = (arm/'engine.log').read_text(errors='replace')
    need('expert cache 9000 slots,' in log and 'CPU expert kernels: AVX-2' in log, 'unexpected routing')
    summary = gate.summary(calls, gate.exposure(log, len(calls)))
    result = runner.safe_result(dict(calls=calls, summary=summary, observation=runner.observe(arm)), mon, startup)
    need(result['safety_ok'], 'unsafe worker')
    save(arm/'result.json', result)
    record(run, 'measured', arm=name, summary=summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--execute', action='store_true', help='take exclusive GPU lease for the frozen screen')
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run
    need(run == run.resolve(strict=True) and run.parent == h.D and re.fullmatch('epoch59-[a-zA-Z0-9]{8}', run.name)
         and run.stat().st_uid == os.getuid() and run.stat().st_mode & 0o777 == 0o700, 'private epoch directory')
    plan, fixtures = freeze(run)
    if not args.execute:
        save(run/'plan.json', plan)
        print('Prepared:', runner.digest(plan))
        return
    need(runner.digest(plan) == runner.digest(guard.load(run/'plan.json')), 'plan drift')
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: h.cancelled.set())
    work = run/'comparison'
    work.mkdir()
    start = now()
    deadline = start + plan['seconds'] - plan['recovery']
    budget(deadline)
    with h.window(run, work):
        gpu = probe(run, work, plan, deadline)
        arms = [measure(run, work, name, plan, fixtures, deadline) for name in plan['order']]
    with guard.locks():
        row, owner = h.admit()
        need(owner == guard.load(work/'restored.json'), 'recovery drift')
        h.attest(row, plan['cfg'], plan['binary'])
    need(now() - start <= plan['seconds'], 'experiment exceeded deadline')
    result = dict(device=gpu, serving=gate.serving(arms), restored=True, elapsed_s=now()-start, deployment=False)
    save(run/'decision.json', result)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
