#!/usr/bin/env python3
"""Prepare immutable, CPU-only prompt counts for a frozen deep256 campaign."""
import argparse
import copy
import hashlib
import json
import multiprocessing
import os
import resource
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import deep256_panel as p
from deep256_panel import digest, need

HERE = Path(__file__).resolve().parent
E_CORES = {22, 23, 24}
# Largest first. Send only these descriptors over the pool's pipes, not rendered text or token IDs.
JOBS = (
    ('cold-260096-0', 260096), ('cold-250000-0', 250000), ('tune-seed', 240000),
    ('profile-240000', 240000), ('prefix', 33792), ('profile-128000', 128000),
    ('warm-seed', 128000), *((f'cold-128000-{i}', 128000) for i in range(6)),
    ('cold-65536-0', 65536), ('grow', p.GROWTH[0]), ('profile-32768', 32768),
    ('cold-32768-0', 32768), ('cold-4096-0', 4096), ('short', None),
)


def _short():
    yield 'graph-warmup', p._body([p._user('What is 6 times 7? Reply only with the integer.')], 64)
    yield 'warmup', p._short_request('warmup', p.CODE)
    for name, _, spec, *_ in p.panel.TASKS:
        yield 'short-'+name, p._body([p._user(p.panel.LANG+spec)], p.panel.CAP)
    yield 'short-read', p._body(p.panel.TOOL_MESSAGES, p.panel.CAP, tools=True)
    for i in range(6):
        for kind, task in (('code', p.CODE), ('prose', p.PROSE)):
            name = f'{kind}-{i}'
            yield name, p._short_request(name, task)
    probe = (p._salt('probe')+'\nWrite a detailed Python standard library programming handbook. '
             'Cover 100 different modules with distinct worked examples, pitfalls and tests. '
             'Continue for as long as possible without repetition.')
    yield 'decode-probe', p._body([p._user(probe)], 16384)


def _requests(f, job):
    """Stop at every first model response, even when a correct answer seems predictable."""
    name, target = job
    if name == 'short':
        for label, body in _short():
            yield label, target, body
    elif name == 'prefix':
        key = p._salt('cached-value')
        archive = f.bundle(target-48, p._salt('cached-system')+'\nArchive.\n',
                           [(.4, f'\nCurrent verification key: {key}\n')], '\nEnd of archive.')
        system = p.message('system', archive)
        for i in range(7):
            label = f'prefix-sibling-{i}' if i else 'prefix-seed'
            user = p._user(p._salt(label)+'\nReturn only the current verification key.')
            yield label, target, p._body([system, user], 64, checkpoint=True, reuse=True)
        opt_out = p.message('system', p._salt('opt-out')+'\n'+archive)
        yield 'prefix-opt-out', target, p._body([opt_out, user], 64)
    elif name == 'grow':
        # _turn measures the template overhead before constructing the first bundle.
        history = p._growth_history()
        yield 'grow-base', None, p._body([*history, p._user('x')], 192, tools=True)
        user, _ = p._turn(f, 0, history)
        yield f'grow-{target}', target, p._body([*history, user], 192, tools=True, checkpoint=True)
    elif name.startswith('cold-') or name == 'warm-seed':
        warm = name == 'warm-seed'
        body, _ = f.needle(target, 'warm-needle' if warm else name, checkpoint=warm)
        yield name, target, body
    else:
        yield name, target, f.code(target, name, checkpoint=name == 'tune-seed')


def _rows(f, job, *, verify=False):
    rows = {}
    for name, target, req in _requests(f, job):
        need(all(m['role'] in ('user', 'system') for m in req['messages']), 'dependent history')
        rendered = f.render(req)
        raw = rendered.encode()
        key = hashlib.sha256(raw).hexdigest()
        if verify:
            n = f.counts.get(key)
        else:
            n = len(f.tok.encode(rendered, parse_special=True))
            f.counts[key] = n
        budget = req['max_tokens']
        need(type(n) is int and 0 < n <= p.CONTEXT-budget, 'missing or oversized fixture: '+name)
        need(target is None or abs(n-target) <= 128, 'fixture size drift: '+name)
        rows[name] = dict(prompt_sha256=key, rendered_bytes=len(raw), prompt_tokens=n,
                          target=target, budget=budget)
    return rows


def _init(f):
    global _fixtures
    _fixtures = f  # Inherited through fork, including the read-mostly tokenizer tables.


def _worker(job):
    return _rows(_fixtures, job)


def _frozen(f, run):
    need(run.resolve() == run and run.stat().st_uid == os.getuid() and run.stat().st_mode & 0o777 == 0o700,
         'unsafe run directory')
    path = run/'manifest.json'
    manifest = p._json(path.read_text())
    # Match run_deep256.digest without importing any lifecycle/host code.
    mid = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    need(path.samefile(run/'configs'/(mid+'.json')), 'unknown frozen campaign')
    need(Path(p.__file__).resolve() == HERE/'deep256_panel.py' and manifest['fixtures'] == f.digest
         and manifest['seed'] == p.panel.SEED, 'fixture digest or seed drift')
    return mid


def _path(run, mid):
    return run/'cpu-fixtures'/(mid+'.json')


def _publish(path, data):
    path.parent.mkdir(mode=0o700, exist_ok=True)
    need(path.parent.resolve() == path.parent and path.parent.stat().st_uid == os.getuid()
         and path.parent.stat().st_mode & 0o777 == 0o700, 'unsafe fixture directory')
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, suffix='.partial') as out:
        json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
        out.flush()
        os.fchmod(out.fileno(), 0o400)
        os.fsync(out.fileno())
        os.link(out.name, path)  # Atomic, no clobber even if two producers race.


def load_into(f, run):
    """Re-render without re-tokenizing. Install counts only after all bindings and sizes pass."""
    run = Path(run)
    mid = _frozen(f, run)
    path = _path(run, mid)
    need(path.resolve() == path and path.is_file() and path.stat().st_uid == os.getuid()
         and path.stat().st_mode & 0o777 == 0o400, 'unsafe fixture manifest')
    data = p._json(path.read_text())
    checksum = data.pop('digest')
    need(checksum == digest(data), 'fixture manifest checksum mismatch')
    need(data['schema'] == 1 and data['manifest'] == mid and data['fixtures'] == f.digest
         and data['context'] == p.CONTEXT and data['seed'] == p.panel.SEED, 'fixture binding mismatch')
    counts = data['counts']
    samples = data['samples']
    # Isolate _turn's template sizing lookup from the caller until verification succeeds.
    check = copy.copy(f)
    check.counts = counts
    seen = set()
    for job in JOBS:
        for name, row in _rows(check, job, verify=True).items():
            need(samples.get(name) == row, 'fixture evidence mismatch: '+name)
            seen.add(name)
    need(seen == samples.keys() and {s['prompt_sha256'] for s in samples.values()} == counts.keys(),
         'unexpected fixture entries')
    need(all(k not in f.counts or f.counts[k] == n for k, n in counts.items()), 'conflicting token counts')
    f.counts.update(counts)
    return checksum


def _child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def prepare(run, workers=3):
    start, cpu, children = time.perf_counter(), time.process_time(), _child_cpu()
    cpus = sorted(E_CORES & os.sched_getaffinity(0))[:workers]
    need(workers in (2, 3) and len(cpus) == workers, 'require two or three of CPUs 22-24')
    os.sched_setaffinity(0, cpus)
    nice = os.nice(max(0, 15-os.nice(0)))
    f = p.fixtures()
    mid = _frozen(f, run)
    path = _path(run, mid)
    need(not path.exists(), 'fixture manifest already published')
    samples = {}
    pool_start = time.perf_counter()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork'),
                             initializer=_init, initargs=(f,)) as pool:
        for group in pool.map(_worker, JOBS):
            need(samples.keys().isdisjoint(group), 'duplicate fixture name')
            samples.update(group)
    elapsed = time.perf_counter()-start
    pool_s = time.perf_counter()-pool_start
    parent_s, worker_s = time.process_time()-cpu, _child_cpu()-children
    counts = {s['prompt_sha256']: s['prompt_tokens'] for s in samples.values()}
    need(len(counts) == len(samples), 'duplicate rendered fixture')
    tokens = sum(counts.values())
    stats = dict(cpus=cpus, nice=nice, workers=workers, prompts=len(samples), tokens=tokens,
                 wall_s=elapsed, pool_wall_s=pool_s, parent_cpu_s=parent_s, worker_cpu_s=worker_s,
                 cpu_s=parent_s+worker_s, tokens_per_s=tokens/elapsed, pool_tokens_per_s=tokens/pool_s)
    data = dict(schema=1, manifest=mid, fixtures=f.digest, context=p.CONTEXT, seed=p.panel.SEED,
                counts=counts, samples=samples, stats=stats)
    data['digest'] = digest(data)
    need(_frozen(f, run) == mid, 'campaign changed during preparation')
    _publish(path, data)
    return dict(path=str(path), digest=data['digest'], fixtures=f.digest, **stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--workers', choices=(2, 3), type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(prepare(args.run_dir, args.workers), sort_keys=True))
