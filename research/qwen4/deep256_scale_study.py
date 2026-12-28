"""Compare aligned Q8_1 scale loads and link (but never launch) the full-shape parity probe."""
import argparse
import itertools
import json
import os
from pathlib import Path
import re

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_k16_study as k16
from deep256_native_build import Build
import deep256_packed_census as census
from deep256_panel import need
import deep256_sm86 as sm86
import deep256_split_study as split
import deep256_stage_study as staging

HERE = Path(__file__).resolve().parent
TRACK = 'q8-scale'
SPLIT = '568eb6881a10525431ca7ab09fc3167e67219a71aa82acefe0253229218a01e8'
SYMBOLS = dict(split.SYMBOLS, producer='deep256_q8_aligned')
HOST = HERE/'deep256_scale_host.cpp'
PROBE = HERE/'deep256_scale_probe.cu'
SHAPES = (512, 8192)


def aligned(source):
    """Use the original producer and one shared, unmodified join in the same executable."""
    load = 'unsigned bits = unsigned(block[0]) | (unsigned(block[1]) << 8);'
    join = 'extern "C" __global__ void deep256_q8_join('
    need(source.count(join) == 1, 'unexpected split ABI')
    producer = source.partition(join)[0]
    need(producer.count(split.SYMBOLS['producer']) == producer.count(load) == 1,
         'unrecognized split producer or byte loads')
    # The activation pointer is four-byte aligned, and x_block is a multiple of 36.
    return producer.replace(split.SYMBOLS['producer'], SYMBOLS['producer']).replace(load, '''uint16_t bits;
                    asm("ld.global.u16 %0, [%1];" : "=h"(bits) : "l"(__cvta_generic_to_global(block)));''')


def host_proof(raw):
    proof = down._json(raw)
    frames = proof['shapes']
    need(down._exact(proof, dict(schema=1, k=2048, t=6, poisons=[90, 165], parity=True, shapes=frames)) and
         type(frames) is list and len(frames) == len(SHAPES), 'incomplete portable parity proof')
    seen = set()
    for n, frame in zip(SHAPES, frames, strict=True):
        hashes = {key: frame[key] for key in ('input_digest', 'output_digest', 'partial_digest')}
        need(all(type(v) is str and re.fullmatch('[a-f0-9]{16}', v) for v in hashes.values()), 'invalid witness')
        seen.update(hashes.values())
        need(down._exact(frame, dict(n=n, output_cells=6*n, partial_cells=24*n, alignment_checks=6*128,
             checked_output_cells=12*n, checked_partial_cells=48*n, output_corruptions_rejected=2,
             partial_corruptions_rejected=2, guard_corruptions_rejected=4, **hashes)),
             'incomplete coverage or missed corruption')
    need(len(seen) == 6, 'duplicate witness across shapes or planes')
    return proof


def device_proof(raw, result):
    """Match an already captured no-listener payload to this build, not a fresh oracle."""
    need(len(raw) <= 1 << 20 and raw.endswith(b'\n') and raw.count(b'\n') == 1, 'bad device frame')
    report = down._json(raw)
    frames = report.get('shapes') if type(report) is dict else None
    need(result['eligible'] is True and type(frames) is list and len(frames) == len(SHAPES) and
         down._exact(report, dict(schema=1, k=2048, t=6, poisons=[90, 165], parity=True, reason=None,
                                  device=dict(major=8, minor=6, sm_count=82), shapes=frames)),
         'unqualified candidate, wrong device or failed parity')

    def node(role, x, y=1):
        stock = role == 'stock'
        return dict(symbol=result['linked'][role]['symbol'], grid=[x, y, 1], block=[256 if stock else 128, 1, 1],
                    dynamic_shared_bytes=13824 if stock else 0)

    def graph(*nodes):
        return dict(node_count=len(nodes), nodes=list(nodes), linear=True, matches=True)

    for n, frame, host in zip(SHAPES, frames, result['host']['shapes'], strict=True):
        join = node('join', 6*n//128)
        dispatch = dict(stock=graph(node('stock', min(n//8, 82*6))),
                        split=graph(node('producer', n//16, 4), join),
                        aligned=graph(node('aligned', n//16, 4), join))
        zero = dict(output_mismatches=0, partial_mismatches=0, stock_mismatches=0,
                    split_partial_mismatches=0, guard_failures=0, input_failures=0)
        expected = {key: host[key] for key in ('n', 'output_cells', 'partial_cells', 'input_digest',
                                               'output_digest', 'partial_digest')}
        need(down._exact(frame, dict(expected, repeats=2, dispatch=dispatch, arms=dict.fromkeys(dispatch, zero))),
             'different graph, fixture, scratch, output or guard')
    return report


def compare(control, candidate, original, changed):
    """Classify the emitted code; byte counts in a source patch do not decide the result."""
    old, new = control['producer'], candidate['producer']
    before, after = original['sites']['producer'], changed['sites']['producer']
    need(not original['failures'] and before['LDG.E.U8'] == 64 and old['LDG'] == 120 and
         old['REG'] == 46 and split.bound(old) == 40, 'different #69 producer')
    need(control['join'] == candidate['join'] and original['sites']['join'] == changed['sites']['join'],
         'different join kernel')
    failures = list(changed['failures'])
    # Keep both the 32-bit quant fetches and read-only weight scales. Only
    # the activation scale loads may change; ptxas can share equal addresses.
    halves = after.get('LDG.E.U16', 0)
    expected = {'LDG.E': before['LDG.E'], 'LDG.E.U16.CONSTANT': before['LDG.E.U16.CONSTANT'],
                'LDG.E.U16': halves}
    if (not 0 < halves <= 32 or sum(expected.values()) != new['LDG'] or
            {op: count for op, count in after.items() if op.startswith('LDG.')} != expected):
        failures.append('scale:unexpected_loads')
    if new['LDG'] >= old['LDG'] or new['sites'] >= old['sites']:
        failures.append('scale:no_reduction')
    if new['REG'] > 48 or split.bound(new) < split.bound(old):
        failures.append('scale:resource_cliff')
    return dict(eligible=not failures, failures=failures, load_sites_saved=old['LDG']-new['LDG'],
                instruction_sites_saved=old['sites']-new['sites'],
                warp_bounds=[split.bound(old), split.bound(new)], registers=[old['REG'], new['REG']])


def _reference(owner, run, inventory):
    guard.private(run, owner.stage.parent.parent, 69)
    folder = run/'q8-split'
    path, obj = folder/'build.json', folder/'split.o'
    guard.owned(path, mode=0o400)
    need(owner.bind(path) == SPLIT, 'unapproved split build')
    old = down._json(path.read_bytes())
    down.verify_build(old)
    result = old['result']
    need(old['track'] == 'q8-split' and result['eligible'] is True and result['census_sha256'] == staging.CENSUS
         and result['image_sha256'] == old['image']['image'] and result['costs']['producer_bound'] == 40 and
         owner.bind(obj) == old['outputs'][str(obj)]['sha256'], 'unverified split control')
    for name in ('deep256_q8_split.cu', 'deep256_q8_split.hpp', 'deep256_q8_k16.hpp'):
        matching = [item['sha256'] for key, item in old['inputs'].items() if Path(key).name == name]
        need(matching == [owner.bind(HERE/name)], 'split baseline source changed')
    grids = result['costs']['grids']
    actual = {s['n']: s['count'] for s in inventory if s['format'] == 'Q8_0' and s['k'] == 2048}
    need(sorted(actual) == list(SHAPES) and {g['n']: g['matrices'] for g in grids} == actual,
         'different full projection shapes')
    return obj, old


def _link(owner, link, probe, control, candidate, symbols):
    pos = link.index(str(owner.stage/'probe.o'))
    link[pos:pos+1] = [str(probe), str(control), str(candidate)]
    binary = sm86.link_probe(owner, link)
    # Check the final executable, not just the separately inspected object files.
    raw = owner.call([down._tool('cuobjdump'), '--dump-resource-usage', '-arch', 'sm_86', binary])
    actual = sm86._resources(raw.decode(), {k: v['symbol'] for k, v in symbols.items()})
    for k, row in actual.items():
        need(all(row[prop] == symbols[k][prop] for prop in ('symbol', 'REG', 'STACK', 'LOCAL', 'SHARED')),
             'linked SM86 entry differs from inspected object')
    return binary, actual


def study(run, source, previous):
    owner = Build(run, TRACK, 75)
    ref = staging.prior(owner, source)
    control, old = _reference(owner, previous, ref['layout']['shapes'])
    _, link = sm86.origin(owner)
    _, flags = census.installed(owner)
    census.check_kernels(ref['image']['kernels'], census.fragments(ref['layout']['shapes']))
    for module in (__file__, staging.__file__, split.__file__, k16.__file__, HOST, PROBE,
                   HERE/'deep256_scale_oracle.hpp'):
        owner.bind(Path(module).resolve())
    stage = owner.stage
    host, proof = stage/'host.o', stage/'host'
    cc = owner.cc[0]
    owner.compile([cc, *k16.HOST_FLAGS], HOST, host)
    owner.call([cc, host, '-o', proof])
    host.chmod(0o400)
    proof.chmod(0o500)
    evidence = host_proof(owner.call([proof], timeout=10))
    before, baseline = sm86.inspect(owner, control, split.SYMBOLS, 'before')
    need(before == old['image'], 'invalid split image')
    with baseline.open() as stream:
        original = split.machine(stream, before['kernels'])
    need(original['sites'] == old['result']['sites'], 'different reference instructions')
    cu, obj = stage/'aligned.cu', stage/'aligned.o'
    cu.write_text(aligned((HERE/'deep256_q8_split.cu').read_text()))
    owner.compile([*flags, '-I'+str(HERE)], cu, obj)
    cu.chmod(0o400)
    obj.chmod(0o400)
    image, sass = sm86.inspect(owner, obj, {'producer': SYMBOLS['producer']}, 'aligned')
    candidate = dict(image['kernels'], join=before['kernels']['join'])
    with sass.open() as producer, baseline.open() as join:
        changed = split.machine(itertools.chain(producer, join), candidate, symbols=SYMBOLS)
    decision = compare(before['kernels'], candidate, original, changed)
    symbols = dict(before['kernels'], aligned=candidate['producer'], stock=ref['image']['kernels']['tpr32'])
    probe = owner.stage/'probe.o'
    owner.compile(owner.nvcc[:-4], PROBE, probe)
    probe.chmod(0o400)
    binary, linked = _link(owner, link, probe, control, obj, symbols)
    after, last = sm86.inspect(owner, control, split.SYMBOLS, 'after')
    need(before == after and down._digest(baseline) == down._digest(last), 'split control changed')
    result = dict(decision, host=evidence, linked=linked, sites=changed['sites']['producer'],
                  census_sha256=staging.CENSUS, split_sha256=SPLIT, image_sha256=image['image'],
                  probe_sha256=down._digest(binary), timed=False, device_parity=False, deployment=False)
    spec = down.device_spec(stage, owner.runtime, [str(binary), '--parity'], 1 << 20)
    owner.seal([baseline, cu, obj, sass, last, host, proof, binary, probe], candidate=image, result=result,
               parity_probe=spec)
    return dict(result, build_sha256=down._digest(stage/'build.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'census', 'previous'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(study(args.run, args.census, args.previous), sort_keys=True, allow_nan=False))
