"""One-core T1 down replay. Route order is observed; per-worker cache residency is not."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import deep256_campaign_avx as avx
import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_campaign_trace as trace
from deep256_matrix_shapes import write
from deep256_native_build import Build
import deep256_packed_census as census
from deep256_panel import need
import deep256_route_boundaries as bounds
import deep256_single_study as single

TRACK = 'vnni-reuse'
SIZES = dict(early=192, late=192, warm=96, rotating=96)
PLAN = 'offsets.txt'


def _visit(stream, receipt, observed, record):
    windows, width = bounds._shape(receipt)
    report = bounds._region(stream, windows, (1,), on_entry=record)
    cpu = report['policies']['cpu_only']
    groups = report['layer_windows']
    need(observed == dict(groups=groups, jobs=sum(cpu['distinct'].values()),
                          cpu_groups=groups-report['miss_histogram'].get('0', 0),
                          cpu_jobs=cpu['distinct']['cpu'], cpu_rows=cpu['entries']['cpu'], rows=320*width)
         and observed['rows'] == sum(cpu['entries'].values()), 'writer differs from native exposure')


def _writer(stream, receipt, observed, bases):
    jobs = []
    reset = True

    def record(layer, expert, rows, hit, first):
        nonlocal reset
        if not hit:
            if rows == 1:
                jobs.append((bases[layer] + expert * down.DOWN_BYTES, reset))
            # Wider CPU work touches another set of weights. Do not silently
            # treat jobs on opposite sides of such a gap as back-to-back.
            reset = rows != 1

    _visit(stream, receipt, observed, record)
    return jobs


def _middle(jobs, n):
    need(len(jobs) >= n, 'short chronological stratum')
    start = (len(jobs)-n)//2
    return [(jobs[start][0], True), *jobs[start+1:start+n]]


def _counts(jobs):
    recent = 0
    older = last = None
    for offset, reset in jobs:
        if reset:
            older = last = None
        recent += offset == last or offset == older
        older, last = last, offset
    return dict(jobs=len(jobs), unique=len({offset for offset, _ in jobs}), recent=recent)


def schedule(stream, panel, observed, bases):
    cuts = panel['route_offsets']
    need(len(panel['cases']) == 22 and len(cuts) == 25 and len(observed) == 24 and len(bases) == 40,
         'incomplete writer roster')
    stream.seek(cuts[1])  # skip startup and the unscored warm prompt
    parts = {'early': [], 'late': []}
    for i, receipt in enumerate(panel['cases'], 1):
        part = 'early' if i <= 16 else 'late'
        parts[part].extend(_writer(stream, receipt, observed[i], bases))
        need(stream.tell() == cuts[i+1], 'wrong writer cut')
    cases = {k: _middle(jobs, SIZES[k]) for k, jobs in parts.items()}
    cases['warm'] = [(bases[0], i == 0) for i in range(SIZES['warm'])]
    cases['rotating'] = [(bases[0] + i*down.DOWN_BYTES, i == 0) for i in range(SIZES['rotating'])]
    jobs = [job for name in SIZES for job in cases[name]]
    summary = dict(strata={k: _counts(v) for k, v in parts.items()},
                   cases={k: _counts(v) for k, v in cases.items()}, unique=_counts(jobs)['unique'])
    raw = ''.join(f'{offset} {int(reset)}\n' for offset, reset in jobs).encode('ascii')
    return raw, summary


def _weights(pack, plan):
    # Hash only the matrices the native probe reads, once per distinct offset.
    offsets = {int(line.split()[0]) for line in plan.read_bytes().splitlines()}
    digest = hashlib.sha256()
    buf = bytearray(down.DOWN_BYTES)
    with pack.open('rb', buffering=0) as stream:
        for start in sorted(offsets):
            stream.seek(start)
            need(stream.readinto(buf) == len(buf), 'truncated selected matrix')
            digest.update(buf)
    return digest.hexdigest()


def _capture(owner, capture):
    guard.private(capture, owner.stage.parent.parent, 49)
    record = census.replay_campaign(capture, census.EVIDENCE, census.JOURNAL)
    need(record['kind'] == guard.TRACE and record['original_outcome'] == 'completed' and
         record['trace']['offloads'] == 0, 'not the released native CPU placement')
    folder = capture/'comparison'/trace.ARM
    routes, panel, receipt = folder/trace.capture.DUMP, folder/'panel.json', folder/'trace.json'
    for path in (Path(__file__).resolve(), Path(census.__file__).resolve(), Path(bounds.__file__).resolve(),
                 panel, receipt, capture/'plan.json'):
        owner.bind(path)
    saved = down._json(panel.read_bytes())
    need(owner.bind(routes) == record['trace']['dump_sha256'] and
         guard.digest(saved) == down._json(receipt.read_bytes())['panel_sha256'], 'changed route capture')
    pack, layers = single._pack(owner)
    stamp = avx.stamp(pack)
    frozen = down._json((capture/'plan.json').read_bytes())
    need(guard.digest(frozen) == record['plan_sha256'] and
         frozen['inputs'][str(pack)]['stamp'] == [str(pack.resolve()), *stamp], 'different captured weights')
    return pack, stamp, layers, routes, saved, record['trace']['requests']


def build(run, capture):
    owner = Build(run, TRACK, 67)
    pack, stamp, layers, routes, saved, observed = _capture(owner, capture)
    with routes.open('rb') as stream:
        raw, summary = schedule(stream, saved, observed, [dn for _, _, dn in layers])
    plan = owner.stage/PLAN
    write(plan, raw)
    matrices = _weights(pack, plan)
    files, sites = single._compile(owner, Path(__file__).resolve().with_name('deep256_reuse.cpp'))
    need(avx.stamp(pack) == stamp, 'changing pack')
    owner.seal([*files, plan], pack=str(pack), pack_stamp=stamp, sites=sites, summary=summary,
               matrices_sha256=matrices, capture_sha256=census.EVIDENCE)
    return dict(build_sha256=down._digest(owner.stage/'build.json'), binary=down._digest(owner.stage/single.EXE),
                plan_sha256=down._digest(plan), summary=summary, sites=sites)


def _inputs(stage, pack, manifest):
    plan = stage/PLAN
    guard.owned(plan, mode=0o400)
    need(manifest['capture_sha256'] == census.EVIDENCE and
         _weights(pack, plan) == manifest['matrices_sha256'], 'different selected weights')
    return plan


def validate(row, mode, core, llc, manifest):
    selection = manifest['summary']
    count = selection['unique']
    expected = dict(core=core, kind=single.CORES[core], llc_bytes=llc, checked_rows=count*2048,
                    nonzero_matrices=count, synthetic_rows=128, parity=True)
    need(down._exact({k: v for k, v in row.items() if k not in SIZES}, expected) and
         down.DOWN_BYTES < llc < avx.RANGE_LENGTHS[2], 'unverified parity or core placement')
    for case, n in SIZES.items():
        actual, truth = row[case], selection['cases'][case]
        need(actual.keys() == {'recent', 'samples'} and truth['jobs'] == n and
             type(actual['recent']) is int and 0 <= actual['recent'] == truth['recent'] < n,
             'changed reuse decisions')
        samples = actual['samples']
        need(type(samples) is list and len(samples) == (17 if mode == 'measure' else 0) and all(
            type(vals) is list and len(vals) == 7 and all(down._positive(x) for x in vals) for vals in samples),
            'invalid or partial S/G/U/R/U/G/S bracket')


def score(rows, llc, manifest):
    need(len(rows) == len(single.ORDER), 'missing core or parity frame')
    for row, (mode, core) in zip(rows, single.ORDER, strict=True):
        validate(row, mode, core, llc, manifest)
    comparisons, failures = {}, []
    for row in rows[2:]:
        need(row['warm']['recent'] == 95 and row['rotating']['recent'] == 0, 'missing recent or cold path')
        for case in SIZES:
            key = row['kind']+'_'+case
            comparisons[key] = {}
            for i, control in enumerate(('stock', 'generic', 'unconditional')):
                triples = [(r[i], r[3], r[6-i]) for r in row[case]['samples']]
                medians, ratio, drift = down._ratios(triples)
                report = dict(ns_per_row=list(medians), ratio=ratio, drift=drift)
                if key in ('P_early', 'P_late') and control == 'stock':
                    report['ci95'] = down._paired_interval(triples)
                    passed = ratio >= 1/.95 and ratio > drift and report['ci95'][0] > 1
                else:
                    passed = (case == 'warm' and control == 'unconditional') or ratio >= 1/1.03
                if not passed:
                    failures.append(key+':'+control)
                comparisons[key][control] = report
    return dict(summary=manifest['summary'], comparisons=comparisons, failures=failures,
                passed=not failures, deployment=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'measure', 'replay'))
    parser.add_argument('run', type=Path)
    parser.add_argument('--capture', type=Path, help='released #49 directory, for build only')
    parser.add_argument('--sha256', help='build digest for measure, decision digest for replay')
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'build':
        need(args.capture and not args.sha256, 'build requires --capture only')
        result = build(args.run, args.capture)
    else:
        need(args.sha256 and not args.capture, 'expected --sha256 only')
        if args.action == 'measure':
            result = single._measure(args.run, args.sha256, issue=67, track=TRACK,
                                     inputs=_inputs, check=validate, decide=score)
        else:
            result = single._replay(args.run, args.sha256, issue=67, track=TRACK, decide=score)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
