"""SM86 packed-Q8 K16 mapping, with a host oracle. Does not launch a kernel."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import deep256_campaign_down as down
from deep256_native_build import Build
import deep256_packed_census as census
from deep256_panel import need
import deep256_sm86 as sm86
import deep256_stage_study as staging

HERE = Path(__file__).resolve().parent
STEM = 'deep256_q8_k16'
HOST = HERE/(STEM+'_host.cpp')
HOST_FLAGS = ['-std=c++20', '-O3', '-ffp-contract=off', '-fno-fast-math']


def coverage(raw):
    row = down._json(raw)
    # Four 13-row tails plus eight complete 16-row tiles. Every MMA register,
    # including the two padded columns and all absent rows, must be checked.
    full = 12*16*8*128
    used = (4*13+8*16)*6
    need(down._exact(row, dict(seed=0x7d339a61, cases=12, integer_dots=full, fragment_outputs=full,
         padded_zero_dots=full-used*128, fp32_outputs=used, k32_counterexample=True,
         gguf_layout_mismatch=True)), 'incomplete K16 host proof')
    return row


def machine(lines, row):
    sites = Counter(m[2] for line in lines if (m := down._SITE.match(line)))
    matrix = {op: n for op, n in sites.items() if op.startswith('IMMA')}
    need(row['symbol'] == STEM and row['IMMA'] == sum(matrix.values()) > 0 and not row['dp4a'] and
         all(op == 'IMMA.16816.S8.S8' for op in matrix) and row['LDG'] and sites['STG.E'] and
         sites['FFMA.FTZ'] and sites['FMUL.FTZ'] and sites['FADD.FTZ'], 'unsupported signed K16 lowering')
    need(not any(row[k] for k in ('LOCAL', 'STACK', 'LDL', 'STL', 'SHARED', 'LDS', 'STS')),
         'spilled or non-register K16 tree')
    return {op: n for op, n in sites.items() if op.startswith(('IMMA', 'FFMA', 'FADD', 'FMUL', 'STG', 'SHFL'))}


def envelope(shapes, stock_regs, candidate_regs):
    """Count launched warps and upper bounds, not active warps or clocks."""
    matched = [s for s in shapes if s['format'] == 'Q8_0' and s['k'] == 2048]
    need(matched and all(s['n'] > 0 and s['n'] % 16 == 0 for s in matched), 'wrong Q8 tiling')
    # SM86: 16 CTAs per SM, 48 warps, 65536 registers in 256-register warp quanta.
    stock_bound = 8*staging.resources(stock_regs, 6*(2048+64*4))
    k16_bound = min(16, 48, 65536//(256*((candidate_regs+7)//8)))
    grids = [dict(n=s['n'], matrices=s['count'], stock_warps=8*min(s['n']//8, 82*6),
                  k16_warps=s['n']//16) for s in matched]
    return dict(grids=grids, stock_warps_per_sm_bound=stock_bound, k16_warps_per_sm_bound=k16_bound,
                tile=dict(rows=16, columns=6, padded_columns=2, k=2048, mma=128, useful_dots=128*16*6,
                          padded_dots=128*16*2, ordered_fmas=16*6*128, useful_tree_adds=16*6*31,
                          pending_fp32_per_lane=4*5, shared_bytes=0, global_intermediate_bytes=0,
                          unique_weight_bytes=16*64*34, unique_activation_extent=6*64*36, output_bytes=16*6*4))


def study(run, source):
    owner = Build(run, 'q8-k16', 62)
    ref = staging.prior(owner, source)
    sm86.origin(owner)
    _, flags = census.installed(owner)
    shapes = ref['layout']['shapes']
    stock = ref['image']['kernels']
    census.check_kernels(stock, census.fragments(shapes))
    with (source/'packed-census/stock/selected.sass').open() as f:
        control = staging.lowering(staging.sections(f, stock)['tpr32'], False, 32)
    folder = owner.stage
    cuda = HERE/(STEM+'.cu')
    for path in (Path(__file__).resolve(), Path(staging.__file__).resolve(), HOST, cuda, HERE/(STEM+'.hpp')):
        owner.bind(path)
    oracle, obj, device = folder/'host-proof', folder/'host.o', folder/'k16.o'
    cc = owner.cc[0]
    owner.compile([cc, *HOST_FLAGS], HOST, obj)
    owner.call([cc, obj, '-o', oracle])
    oracle.chmod(0o500)
    proof = coverage(owner.call([oracle], timeout=10))
    owner.compile(flags, cuda, device)
    image, sass = sm86.inspect(owner, device, {'k16': STEM}, 'k16')
    for p in (obj, device):
        p.chmod(0o400)
    row = image['kernels']['k16']
    with sass.open() as f:
        sites = machine(f, row)
    costs = envelope(shapes, stock['tpr32']['REG'], row['REG'])
    result = dict(proof=proof, sites=sites, costs=costs, stock=control, stock_regs=stock['tpr32']['REG'],
                  registers=row['REG'], image_sha256=image['image'], census_sha256=staging.CENSUS,
                  timed=False, device_parity=False, deployment=False)
    owner.seal([oracle, obj, device, sass], image=image, result=result)
    return dict(result, build_sha256=down._digest(folder/'build.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('census', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(study(args.run, args.census), sort_keys=True, allow_nan=False))
