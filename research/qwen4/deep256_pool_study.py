"""Replay complete native CPU pool calls from the device-planned routing trace."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import deep256_campaign_avx as avx
import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_matrix_shapes import write
from deep256_native_build import Build
from deep256_panel import need
import deep256_reuse_study as reuse
import deep256_single_study as single

TRACK = 'vnni-pool'
ORDER = (('check', None), ('measure', None))
PRIMARY = ('early', 'late')
CALLS = {**dict.fromkeys(PRIMARY, 128),
         **{f'{kind}{n}': 32 for kind in ('warm', 'rotating') for n in range(1, 9)}}
SIZES = (down.GU_BYTES, down.GU_BYTES, down.DOWN_BYTES)
DOWN = '_ZN6strata7kernels3cpu16native_down_rowsERKNS1_9NativeFmtEPKhPKPKviPKPfii'
PLAN = 'pool.txt'


def _writer(stream, receipt, observed):
    groups = []
    current = None

    def record(layer, expert, rows, hit, first):
        nonlocal current
        if first:
            current = None
        if not hit:
            if current is None:
                current = []
                groups.append((current, not groups))
            current.append(((layer, expert), rows))

    reuse._visit(stream, receipt, observed, record)
    need(len(groups) == observed['cpu_groups'] and sum(len(g) for g, _ in groups) == observed['cpu_jobs'] and
         sum(w for g, _ in groups for _, w in g) == observed['cpu_rows'], 'lost native dispatch')
    return groups


def _counts(rows):
    widths = Counter(w for group, _ in rows for _, w in group)
    return dict(calls=len(rows), jobs=widths.total(), tokens=sum(k*n for k, n in widths.items()),
                singletons=widths[1], widths={str(k): v for k, v in widths.items()},
                segments=sum(reset for _, reset in rows))


def schedule(stream, panel, observed, layers):
    cuts = panel['route_offsets']
    need(len(panel['cases']) == 22 and len(cuts) == 25 and len(observed) == 24 and len(layers) == 40,
         'incomplete writer roster')
    stream.seek(cuts[1])
    parts = {k: [] for k in PRIMARY}
    for i, receipt in enumerate(panel['cases'], 1):
        parts['early' if i <= 16 else 'late'].extend(_writer(stream, receipt, observed[i]))
        need(stream.tell() == cuts[i+1], 'wrong writer cut')
    cases = {k: reuse._middle(v, CALLS[k]) for k, v in parts.items()}
    for kind in ('warm', 'rotating'):
        for width in range(1, 9):
            key = f'{kind}{width}'
            cases[key] = [([((0, i if kind == 'rotating' else 0), width)], i == 0) for i in range(CALLS[key])]

    # Preserve the physical job order and duplicate visits without loading the same weights twice.
    ids, lines = {}, []
    for name in CALLS:
        for group, reset in cases[name]:
            jobs = ' '.join(f'{ids.setdefault(pair, len(ids))} {width}' for pair, width in group)
            lines.append(f'{int(reset)} {len(group)} {jobs}\n')
    offsets = [tuple(base+expert*size for base, size in zip(layers[layer], SIZES, strict=True))
               for layer, expert in ids]
    header = f'POOL1 {len(ids)}\n'+''.join(f'{g} {u} {d}\n' for g, u, d in offsets)
    summary = dict(strata={k: _counts(rows) for k, rows in parts.items()},
                   cases={k: _counts(rows) for k, rows in cases.items()}, experts=len(ids))
    return (header+''.join(lines)).encode('ascii'), summary


def _matrices(pack, plan):
    with plan.open('rb') as f:
        magic, count = f.readline().split()
        need(magic == b'POOL1' and 32 <= int(count) <= 40*256, 'invalid pool plan')
        ranges = sorted((offset, n) for _ in range(int(count))
                        for offset, n in zip(map(int, f.readline().split()), SIZES, strict=True))
    digest = hashlib.sha256()
    buf = memoryview(bytearray(max(SIZES)))
    end = 0
    with pack.open('rb', buffering=0) as f:
        for offset, length in ranges:
            need(offset >= end, 'overlapping pool matrices')
            end = offset+length
            f.seek(offset)
            block = buf[:length]
            need(f.readinto(block) == length, 'short pool matrix')
            digest.update(block)
    return digest.hexdigest()


def build(run, capture, *, issue=73, track=TRACK, paced_source=None):
    owner = Build(run, track, issue)
    stage = owner.stage
    owner.bind(Path(__file__).resolve())
    if paced_source is not None:
        owner.bind(paced_source)
    if issue == 83:
        for name in ('deep256_paced_study.py', 'deep256_isolation.py', 'deep256_host.py'):
            owner.bind(Path(__file__).resolve().with_name(name))
    pack, stamp, layers, routes, panel, observed = reuse._capture(owner, capture)
    with routes.open('rb') as stream:
        raw, summary = schedule(stream, panel, observed, layers)
    counts = summary['strata'].values()
    need([sum(row[k] for row in counts) for k in ('calls', 'jobs', 'tokens', 'singletons')] ==
         [5442, 6625, 7590, 5900], 'different device-planned writer exposure')
    plan = stage/PLAN
    write(plan, raw)
    digest = _matrices(pack, plan)
    cpu = owner.sm/'libstrata_kernels_cpu.a'
    flags, _ = owner.recipe('src/kernels/cpu/iq_avx2.cpp')
    need(owner.bind(cpu) == '201afa646b8e36857dfefa0e44aea41ffb47f49f19914ffcd11a19c793aa7f33' and
         '-DSTRATA_OWN_CPU_QUANT=1' in flags and '-DSTRATA_VERIFY_MAX_T=8' in flags and '-mavx2' in flags,
         'unapproved pool or geometry')
    files, sites = single._compile(owner, Path(__file__).with_name('deep256_pool.cpp').resolve(),
                                   driver_flags=flags[:-4] + (['-DDEEP256_PACED=1'] if paced_source else []),
                                   extra_link=('-Wl,--wrap='+DOWN, cpu))
    need(avx.stamp(pack) == stamp, 'changing pool weights')
    owner.seal([*files, plan], pack=str(pack), pack_stamp=stamp, sites=sites, summary=summary,
               matrices_sha256=digest, capture_sha256=reuse.census.EVIDENCE)
    return dict(build_sha256=down._digest(stage/'build.json'), binary=down._digest(stage/single.EXE),
                plan_sha256=down._digest(plan), summary=summary, sites=sites)


def _inputs(stage, pack, manifest):
    plan = stage/PLAN
    guard.owned(plan, mode=0o400)
    need(manifest['capture_sha256'] == reuse.census.EVIDENCE and
         _matrices(pack, plan) == manifest['matrices_sha256'], 'changed pool weights')
    return plan


def validate(row, mode, core, llc, manifest, *, paced=False):
    need((mode, core) in ORDER and avx.LAYOUT_BYTES < llc < 32*avx.LAYOUT_BYTES, 'wrong pool cache or phase')
    placement = row['placement']
    cases = row['cases']
    need(down._exact(row, dict(workers=13, placement=placement, synthetic_rows=128, parity=True, cases=cases)) and
         type(placement) is list and len(placement) == 14 and all(type(i) is int and 0 <= i < 28 for i in placement)
         and len(set(placement)) == 14 and cases.keys() == CALLS.keys(), 'incomplete pool placement or cases')
    for key, calls in CALLS.items():
        frame, expected = cases[key], manifest['summary']['cases'][key]
        recent, samples = frame['recent_rows'], frame['samples']
        singletons = expected['singletons']*2048
        extra = {}
        if paced:
            age = frame['hot_age']
            need(type(age) is list and len(age) == 3 and all(type(n) is int and n >= 0 for n in age)
                 and sum(age) == sum(recent[1:]), 'invalid worker-local hot-range ages')
            extra['hot_age'] = age
        need(expected['calls'] == calls and down._exact(frame, dict(calls=calls, jobs=expected['jobs'],
             tokens=expected['tokens'], fixed_rows=singletons, wide_rows=expected['tokens']*2048-singletons,
             recent_rows=recent, samples=samples, **extra)), 'pool call or dispatch mismatch')
        need(type(recent) is list and len(recent) == 3 and all(type(n) is int and n >= 0 for n in recent) and
             sum(recent) == singletons and (not singletons or recent[0] > 0) and
             (key != 'warm1' or recent[0] < singletons), 'wrong worker-local selection')
        need(type(samples) is list and len(samples) == (17 if mode == 'measure' else 0) and
             all(type(t) is list and len(t) == 5 and all(down._positive(ns) and ns < 1e9 for ns in t)
                 for t in samples), 'invalid or partial S/F/R/F/S bracket')


def score(rows, llc, manifest, *, paced=False):
    need(len(rows) == len(ORDER), 'missing pool parity or timing frame')
    for row, (mode, core) in zip(rows, ORDER, strict=True):
        validate(row, mode, core, llc, manifest, paced=paced)
    need(rows[0]['placement'] == rows[1]['placement'], 'pool placement drift')
    failures = {k: [] for k in ('fixed', 'recent', 'recent_vs_fixed')}
    comparisons = {}
    for key in CALLS:
        samples = rows[1]['cases'][key]['samples']
        comparisons[key] = result = {}
        series = dict(fixed=[(a, (b+d)/2, e) for a, b, _, d, e in samples],
                      recent=[(a, c, e) for a, _, c, _, e in samples],
                      recent_vs_fixed=[(b, c, d) for _, b, c, d, _ in samples])
        for arm, triples in series.items():
            medians, ratio, drift = down._ratios(triples)
            report = result[arm] = dict(ns_per_call=list(medians), ratio=ratio, drift=drift)
            if key in PRIMARY:
                report['ci95'] = down._paired_interval(triples)
                passed = ratio >= 1/.95 and ratio > drift and report['ci95'][0] > 1
            else:
                passed = ratio >= 1/1.03
            if not passed:
                failures[arm].append(key)
    fixed, recent = not failures['fixed'], not failures['recent']
    winner = 'stock'
    if fixed:
        winner = 'fixed'
    if recent and (not fixed or not failures['recent_vs_fixed']):
        winner = 'recent'
    return dict(summary=manifest['summary'], comparisons=comparisons, failures=failures, selection=winner,
                recent_rows={k: rows[1]['cases'][k]['recent_rows'] for k in CALLS}, deployment=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'measure', 'replay'))
    parser.add_argument('run', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'build':
        need(args.capture and not args.sha256, 'build requires --capture only')
        result = build(args.run, args.capture)
    else:
        need(args.sha256 and not args.capture, 'expected --sha256 only')
        if args.action == 'measure':
            result = single._measure(args.run, args.sha256, issue=73, track=TRACK, inputs=_inputs,
                                     check=validate, decide=score, order=ORDER)
        else:
            result = single._replay(args.run, args.sha256, issue=73, track=TRACK, decide=score)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
