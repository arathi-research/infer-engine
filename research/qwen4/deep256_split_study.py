"""Check a two-launch signed T6 mapping without accessing a CUDA device."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_k16_study as k16
from deep256_native_build import Build
import deep256_packed_census as census
from deep256_panel import need
import deep256_sm86 as sm86
import deep256_stage_study as staging

HERE = Path(__file__).resolve().parent
STEM = 'deep256_q8_split'
HOST = HERE/(STEM+'_host.cpp')
SYMBOLS = {'producer': 'deep256_q8_partial', 'join': 'deep256_q8_join'}
REFERENCE = 'a93fb0355a52049bc01d20ce380285d8a58b3c0a62bfbb8b910a2d614ab90be0'


def coverage(raw):
    report = down._json(raw)
    # Four each of 13, 16 and 19 rows. The last case spans two tiles.
    outputs = 4*(13+16+19)*6
    dots = 4*(1+1+2)*16*8*128
    need(down._exact(report, dict(cases=12, full_cases=4, tail_cases=8, tail_13_cases=4,
         signed_extreme_cases=2, scale_cases=12, integer_dots=dots, fragment_outputs=dots,
         padded_zero_dots=dots-outputs*128, fp32_outputs=outputs, single_write_partials=4*outputs,
         single_write_outputs=outputs, guard_cases=12, wrong_join_rejected=1)), 'incomplete split host proof')
    return report


def machine(lines, kernels, *, symbols=SYMBOLS):
    names = {v: k for k, v in symbols.items()}
    blocks = {}
    ops = None
    for line in lines:
        name = down._section(line)
        if name is not None:
            ops = None
            if name in names:
                role = names[name]
                need(role not in blocks, 'duplicate split entry')
                ops = blocks[role] = Counter()
        elif ops is not None and (match := down._SITE.match(line)):
            ops[match[2]] += 1
    need(blocks.keys() == kernels.keys() == symbols.keys(), 'missing split entry')
    failures = []
    for key, row in kernels.items():
        sites = blocks[key]
        need(row['symbol'] == symbols[key] and row['LDG'] and sites['STG.E'], 'wrong split memory path')
        if any(row[k] for k in ('STACK', 'LOCAL', 'LDL', 'STL')):
            failures.append(key+':local')
        if any(op.startswith(('ATOM', 'RED.')) for op in sites):
            failures.append(key+':atomic')
        if row['dp4a'] or any('MMA' in op and op != 'IMMA.16816.S8.S8' for op in sites):
            failures.append(key+':arithmetic')
    p, j = blocks['producer'], blocks['join']
    source, join = kernels['producer'], kernels['join']
    # Four independent warps per split, four splits per tile. The producer's
    # two ranks and four chunks per rank must actually be unrolled here.
    if not (source['IMMA'] == p['IMMA.16816.S8.S8'] == 8 and
            p['FFMA.FTZ'] == p['FMUL.FTZ'] == 32 and p['FADD.FTZ'] == 16):
        failures.append('producer:ordered_sites')
    if not (source['SHARED'] == 4*32*4*4 and source['STS'] and source['LDS'] and
            sum(n for op, n in p.items() if op.startswith('BAR.SYNC')) == 1):
        failures.append('producer:subtree_exchange')
    if not (join['IMMA'] == join['SHARED'] == join['LDS'] == join['STS'] == 0 and
            join['LDG'] == 4 and j['FADD.FTZ'] == 3 and j['STG.E'] == 1 and not j['FFMA.FTZ']):
        failures.append('join:tree')
    return dict(sites={k: dict(v) for k, v in blocks.items()}, failures=failures)


def bound(row):
    # SM86 only: 4 warps per 128-thread CTA, 256-register warp quanta,
    # 256-byte shared allocations with 1 KiB reserved per CTA.
    regs = 4*256*((row['REG']+7)//8)
    smem = 1024+256*((row['SHARED']+255)//256)
    return 4*min(16, 48//4, 65536//regs, 102400//smem)


def envelope(shapes, stock_regs, previous_regs, kernels):
    ref = k16.envelope(shapes, stock_regs, previous_regs)
    grids = ref['grids']
    need({r['n'] for r in grids} == {512, 8192} and len(grids) == 2, 'unexpected K16 inventory')
    for row in grids:
        n = row['n']
        ctas = n//16*4
        scratch = 4*6*n*4
        row.update(producer_ctas=ctas, producer_warps=4*ctas, join_ctas=(6*n+127)//128,
                   scratch_bytes=scratch, intermediate_bytes=2*scratch)
    common, = [r for r in grids if r['n'] == 512]
    producer = bound(kernels['producer'])
    return dict(grids=grids, stock_bound=ref['stock_warps_per_sm_bound'],
                previous_bound=ref['k16_warps_per_sm_bound'], producer_bound=producer,
                join_bound=bound(kernels['join']), launches=2, mma_per_warp=8, mma_per_tile=16*8,
                useful_dots=128*16*6, padded_dots=128*16*2, partials_per_output=4,
                enough_parallelism=common['producer_ctas'] >= 82 and common['producer_warps'] >= 512 and
                producer >= ref['k16_warps_per_sm_bound'])


def study(run, source, previous):
    owner = Build(run, 'q8-split', 69)
    ref = staging.prior(owner, source)
    guard.private(previous, run.parent, 62)
    proof = previous/'q8-k16/build.json'
    guard.owned(proof, mode=0o400)
    need(owner.bind(proof) == REFERENCE, 'different single-warp reference')
    manifest = down._json(proof.read_bytes())
    down.verify_build(manifest)
    prior = manifest['result']
    shapes = ref['layout']['shapes']
    stock = ref['image']['kernels']
    census.check_kernels(stock, census.fragments(shapes))
    regs = stock['tpr32']['REG']
    need(prior['census_sha256'] == staging.CENSUS and prior['stock_regs'] == regs and
         prior['costs'] == k16.envelope(shapes, regs, prior['registers']), 'mismatched baselines')
    sm86.origin(owner)
    _, flags = census.installed(owner)
    device = HERE/(STEM+'.cu')
    for path in (Path(__file__).resolve(), Path(k16.__file__).resolve(), Path(staging.__file__).resolve(),
                 HOST, device, HERE/(STEM+'.hpp')):
        owner.bind(path)
    stage = owner.stage
    cc = owner.cc[0]
    oracle, obj, cuda = stage/'proof', stage/'host.o', stage/'split.o'
    owner.compile([cc, *k16.HOST_FLAGS], HOST, obj)
    owner.call([cc, obj, '-o', oracle])
    oracle.chmod(0o500)
    arithmetic = coverage(owner.call([oracle], timeout=10))
    owner.compile(flags, device, cuda)
    image, sass = sm86.inspect(owner, cuda, SYMBOLS, 'split')
    for path in (obj, cuda):
        path.chmod(0o400)
    kernels = image['kernels']
    with sass.open() as stream:
        emitted = machine(stream, kernels)
    costs = envelope(shapes, regs, prior['registers'], kernels)
    failures = emitted['failures']
    if not costs['enough_parallelism']:
        failures.append('parallelism')
    result = dict(proof=arithmetic, sites=emitted['sites'], costs=costs, failures=failures, eligible=not failures,
                  resources={k: {f: r[f] for f in ('REG', 'STACK', 'SHARED', 'LOCAL', 'LDL', 'STL', 'sites')}
                             for k, r in kernels.items()}, image_sha256=image['image'], reference_sha256=REFERENCE,
                  census_sha256=staging.CENSUS, timed=False, device_parity=False, deployment=False)
    owner.seal([oracle, obj, cuda, sass], image=image, result=result)
    return dict(result, build_sha256=down._digest(stage/'build.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'census', 'previous'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(study(args.run, args.census, args.previous), sort_keys=True, allow_nan=False))
