#!/usr/bin/env python3
"""One fixed-routing stock / Wave164 / fused-reset / Wave164 / stock experiment on infer."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess

import deep256_panel as panel
import deep256_productivity as productivity
import deep256_repairs as repairs
import deep256_traces as traces

ORDER = ('stock', 'selective', 'fused', 'selective', 'stock')
SECONDS = 75 * 60
SELECTIVE_SHA = 'ab66a56f889dbb6da1b15a569e600d76860483b67ef857675fa6bb9e7140af87'
REFERENCE_PINS = {
    'parity/stock': '3060307c1641629e0e16ff1fd850470a86bcacd3fc7c35cc9a3be254a8ef342c',
    'parity/candidate': 'ee52d1cc952448f82d4c74865923d691d6df9c3f6a18b49f7a7b85cb9e2c42bd',
    'sweep/k8v4_sweep': 'e17bfc6d6ee6f71982c213f945cc0f570fa075f755acc1a26083dc7b1a6c0f6e',
}


def required_path(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(name + ' must name the required historical artifact')
    return Path(value)


def parent_path():
    return required_path('DEEP256_REPAIRS_PARENT')


def pin(run, parent, reference, selective):
    import deep256_host as h
    from deep256_host import guard, need

    inputs = {reference/name: digest for name, digest in REFERENCE_PINS.items()}
    inputs[selective] = SELECTIVE_SHA
    exe = parent['cfg']['exe']
    inputs[Path(exe)] = parent['files'][exe]['sha256']
    outputs = run/'fused/outputs.sha256'
    need(guard.sha(outputs) == 'b4443b050cd29e7b6e0dfff574a59d7bed7cf80555c0db14ed2d43a0a89ef7a8',
         'unrecognized fused build')
    pins = {name: digest for digest, name in (line.split() for line in outputs.read_text().splitlines())}
    for name in ('strata', 'parity', 'sweep'):
        path = run/'fused'/name
        need(path.resolve(strict=True) == path and path.stat().st_uid == os.getuid(), 'unsafe fused artifact')
        inputs[path] = pins[name]
    for path in (Path(__file__), Path(repairs.__file__), Path(productivity.__file__), h.SRC/'quality_sandbox.py'):
        inputs[path] = guard.sha(path)
    for path, digest in inputs.items():
        need(guard.sha(path) == digest, 'artifact drift: '+path.name)
    return {str(k): v for k,v in inputs.items()}


def budget(deadline):
    import deep256_host as h
    from deep256_host import need, now

    need(not h.cancelled.is_set() and now() < deadline, 'cancelled or experiment limit')
    need(shutil.disk_usage(h.D).free >= 16 << 30, 'disk reserve')


def probes(run, work, cfg, hashes, deadline, reference):
    import deep256_host as h
    from deep256_host import guard, need, record, save

    def launch(label, binary, *args):
        budget(deadline)
        need(guard.sha(binary) == hashes[str(binary)], 'probe changed')
        h.hr.assert_switch_lease(h.rt, retained=True)
        h.unowned(h.rt)
        h.clients()
        record(run, 'probe', arm=label)
        command = ['systemd-run','--user','--quiet','--collect','--wait','--pipe','--working-directory='+str(work),
                   '-p','RuntimeMaxSec=180','-p','MemoryMax=8G','-p','MemorySwapMax=0','-p','LimitCORE=0',
                   '-p','UMask=0077','-p','KillMode=control-group','/usr/bin/env','-i','HOME='+str(work),
                   'PATH=/usr/bin:/bin','CUDA_VISIBLE_DEVICES=0','CUDA_DEVICE_ORDER=PCI_BUS_ID',
                   'LD_LIBRARY_PATH='+':'.join(cfg['lib_dirs']),'STRATA_QSA_ROWS=1','STRATA_ATTN_DAILY=1',binary,*args]
        log = work/(label+'.log')
        with log.open('x') as out:
            rc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT).returncode
        h.unowned(h.rt)
        h.clients()
        need(rc == 0, label+' failed')
        return log.read_text()

    parity = {}
    for name, binary in [('stock', reference/'parity/stock'), ('selective', reference/'parity/candidate'),
                         ('fused', run/'fused/parity')]:
        raw = work/(name+'.raw')
        log = launch('parity-'+name, binary, raw)
        need(raw.stat().st_size == 85215352 and 'PASS replay windows=111 streams=2' in log and
             (name == 'stock' or 'PASS force-private-replay windows=111 streams=2 private_calls=222' in log),
             'incomplete graph evidence')
        parity[name] = guard.sha(raw)
    save(work/'parity.json', parity)
    need(len(set(parity.values())) == 1, 'score/ID divergence')
    for i, name in enumerate(ORDER[1:4]):
        binary = run/'fused/sweep' if name == 'fused' else reference/'sweep/k8v4_sweep'
        log = launch(f'sweep-{i}-{name}', binary, '--mode','paired','--iters','40')
        rows = [json.loads(line) for line in log.splitlines() if line.startswith('{')]
        need(rows[0]['kv'] == 'K8V4' and rows[-1]['cases'] == 48 and rows[-1]['wave_cases'] == 12
             and all(row['parity'] == 'scores_ids_k8v4_bit_exact' for row in rows[1:-1]), 'K8V4 sweep')
        save(work/f'sweep-{i}.json', rows)
    record(run, 'parity-and-sweep-passed')


def measure(run, work, label, cfg, binary_hash, fixtures, tasks, deadline):
    import deep256_host as h
    from deep256_host import need, record, save
    import run_deep256 as runner

    budget(deadline)
    arm = work/label
    arm.mkdir()
    save(arm/'config.json', dict(cfg=cfg, fixtures=fixtures.digest))
    h.coord.set_gpu_state('running',label,run.name,'deep256')
    record(run, 'launch', arm=label)
    with h.private_trial(arm, cfg, binary_hash) as (mon, key, startup):
        warm = runner.warm(mon, key)
        save(arm/'warmup.json', dict(startup_s=startup, warmup_s=warm))

        def chat(body):
            budget(deadline)
            row = mon.chat(key, body)
            runner.append_sample(arm, row)
            return row

        result = productivity.workload(chat, fixtures, tasks, repairs.grade)
    need(traces.released(arm), 'missing release evidence')
    runner.safe_result(result, mon, startup)
    result['observation'] = runner.observe(arm)
    need(result['safety_ok'] and 'deterministic mode ON' in (arm/'engine.log').read_text(errors='replace'),
         'unsafe or non-deterministic launch')
    need((len(result['observation']['graphs']) > 7) == ('STRATA_VERIFY_WAVE164' in cfg['extra_env']),
         'unexpected graph count')
    result['signature'] = productivity.signature(result)
    save(arm/'result.json', result)
    record(run, 'measured', arm=label, summary=result['summary'], signature=result['signature'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--execute', action='store_true', help='reserve the GPU after a sealed CPU-only preparation')
    args = parser.parse_args()
    parent_dir = parent_path()
    reference = required_path('DEEP256_REPAIRS_REFERENCE')
    selective_binary = required_path('DEEP256_REPAIRS_SELECTIVE')
    import deep256_host as h
    from deep256_host import guard, need, now, save
    import run_deep256 as runner

    os.umask(0o077)
    run = args.run
    need(run == run.resolve(strict=True) and run.parent == h.D and run.name.startswith('epoch14-')
         and run.stat().st_uid == os.getuid() and run.stat().st_mode & 0o777 == 0o700, 'private epoch directory')
    parent, fixtures = runner.frozen(parent_dir, panel)
    hashes = pin(run, parent, reference, selective_binary)
    control = runner.changed(parent['cfg'], 'STRATA_DETERMINISTIC', '1')
    selective = runner.changed(runner.changed(control, 'exe', str(selective_binary)), 'STRATA_VERIFY_WAVE164', '1')
    configs = dict(stock=control, selective=selective, fused=runner.changed(selective, 'exe', str(run/'fused/strata')))
    manifest = dict(order=list(ORDER), configs=configs, inputs=hashes, seed=panel.panel.SEED,
                    fixtures=fixtures.digest, parent=runner.digest(parent), repairs=repairs.preflight(), seconds=SECONDS)
    if not args.execute:
        save(run/'plan.json', manifest)
        print('Prepared:', runner.digest(manifest))
        return
    need(runner.digest(manifest) == runner.digest(guard.load(run/'plan.json')), 'preflight or artifact drift')
    tasks = repairs.tasks()
    need(len(tasks) == len({t.name for t in tasks}) == 8, 'expected eight independent tasks')
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: h.cancelled.set())
    work = run/'comparison'
    work.mkdir()  # One acquisition only: no automatic retry after a partial block.
    deadline = now()+SECONDS
    arms = []
    with h.window(run, work):
        probes(run, work, control, hashes, deadline, reference)
        for i, name in enumerate(ORDER, 1):
            cfg = configs[name]
            arms.append(measure(run, work, f'{i:03}-{name}', cfg, hashes[cfg['exe']], fixtures, tasks, deadline))
    with guard.locks():
        row, owner = h.admit()
        need(owner == guard.load(work/'restored.json'), 'recovery drift')
        h.attest(row, parent['cfg'], hashes[parent['cfg']['exe']])
    a,b,c,d,e = arms
    result = dict(selective_first=productivity.compare(a,b,e), selective_second=productivity.compare(a,d,e),
                  fused=productivity.compare(b,c,d), restored=True, elapsed_s=SECONDS-(deadline-now()), deployment=False)
    save(run/'decision.json', result)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
