"""Identify the packed decoder from the actual loader, GGUF header and coding cuts (no device)."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_campaign_trace as trace
import deep256_dense_build as dense
from deep256_native_build import Build
from deep256_panel import need
import deep256_sm86 as sm86
from run_deep256_decision_replay import replay_campaign

JOURNAL = 'd00eca1dc06d74d34d11a3841708299944797b81adba83cdfb9cee3ff2e62291'
EVIDENCE = '35024c8f1944c1d9b1db1765980071c5d58a10f55e9aeb932a2f18a8417d918e'
Q8_HEADER = 'src/kernels/cuda/q8_sm60.cuh'
SOURCE = 'src/kernels/cuda/native_mmvq.cu'
PINS = {
    Q8_HEADER: 'ccef820ce8bb1cffe441632c93e3d08fa2e8966fc96668af90305fdb3c812b5a',
    SOURCE: dense.STOCK['native_mmvq'][0],
    'src/core/verify.cpp': '53b718be5192da474029e093c656a6e63b67b0b08ffca332b29ce1c1989595a0',
    'src/core/native_dense.cpp': 'dd254c69ce3ae9f6036d67895b978104d1d10eb06225b3b10e318a94c19baa72',
    'src/core/nv_defaults.cpp': '2eb1f8926cfa45a9b16b8ec24b551ee825ddbb43231ffe21ea769f66095902f2',
}
SHARED = {'ffn_gate_shexp': (2048, 512), 'ffn_up_shexp': (2048, 512), 'ffn_down_shexp': (512, 2048)}
GDN = {'attn_qkv': (2048, 8192), 'attn_gate': (2048, 4096), 'ssm_out': (4096, 2048)}
QSA = {'attn_q': (2048, 8192), 'attn_k': (2048, 512), 'attn_v': (2048, 512), 'attn_output': (4096, 2048)}
ROLES = SHARED | GDN | QSA
# The installed reader reads metadata and tensor descriptors only. No tensor bytes leave the file.
_HEADER = '''
import json, runpy, sys
model = runpy.run_path(sys.argv[1])['GGUFFile'](sys.argv[2])
rows = [[t.name, t.type_name, t.shape, t.offset, t.expected_bytes()] for t in model.tensors]
print(json.dumps([model.data_start, rows]))
'''


def projection(name):
    parts = name.split('.')
    return len(parts) == 4 and parts[0] == 'blk' and parts[2] in ROLES and parts[3] == 'weight'


def inventory(index, header, size, log):
    """The index describes the arena, not the source type passed to NativeDense::load."""
    names = {f'blk.{layer}.{role}.weight': shape for layer in range(40)
             for role, shape in (SHARED | (QSA if layer % 4 == 3 else GDN)).items()}
    arena = {}
    for row in index.splitlines():
        if row and not row.startswith('#'):
            name, *fields = row.split()
            if projection(name):
                need(name not in arena and len(fields) == 18, 'ambiguous pack row')
                arena[name] = tuple(map(int, fields[6:8]))
    need(names == arena, 'missing or wrong pack projection')
    start, tensors = header
    need(type(start) is int and 0 < start < size, 'invalid GGUF data start')
    seen, bounds, counts = set(), [], Counter()
    for name, fmt, shape, offset, nbytes in tensors:
        need(name not in seen and type(offset) is int and offset >= 0 and offset % 32 == 0 and
             type(nbytes) is int and nbytes > 0 and start+offset+nbytes <= size, 'invalid GGUF extent or duplicate')
        seen.add(name)
        bounds.append((offset, offset+nbytes))
        if not projection(name):
            continue
        need(name in names and down._exact(shape, list(names[name])), 'wrong GGUF projection')
        k, n = shape
        if fmt == 'Q8_0':
            need(nbytes == k//32*34*n, 'wrong Q8_0 matrix bytes')
        counts[fmt, k, n, nbytes] += 1
    bounds.sort()
    need(names.keys() <= seen and all(a[1] <= b[0] for a, b in zip(bounds, bounds[1:])),
         'missing projection or overlapping GGUF tensors')
    rows = [dict(format=f, k=k, n=n, count=count, bytes=count*b) for (f, k, n, b), count in sorted(counts.items())]
    packed = [r for r in rows if r['format'] == 'Q8_0']
    count, total = (sum(r[key] for r in packed) for key in ('count', 'bytes'))
    # Match the observed loader, not the stale minimum in the packed-layout comment.
    switch = [s for s in log.splitlines() if s.startswith('strata: sm_86 (Ampere):')]
    witness = [s for s in log.splitlines() if s.startswith('native dense: STRATA_Q8_INPLACE=')]
    need(len(switch) == 1 and {'Q8_INPLACE', 'Q8_INPLACE_MIN_OUT', 'Q8_SM60_BPS'} <= set(switch[0].split()) and
         count > 0 and witness == [f'native dense: STRATA_Q8_INPLACE=1 packed {count} Q8_0 matrices in-place '
                                    f'({total/(1 << 20):.1f} MiB, +0.0 MiB VRAM)'], 'unreconciled Q8 loader')
    return dict(projections=len(names), packed=count, packed_bytes=total, shapes=rows)


def widths(lines, requests):
    """Use #49's already authenticated request stream, not the old host-planned trace."""
    need(len(requests) == 24, 'incomplete request panel')
    strata = [Counter(), Counter()]
    current, logical, seq = None, Counter(), 0
    for line in lines:
        if line.startswith(b'REQUEST '):
            need(current is None and line == f'REQUEST {seq}\n'.encode() and seq < 24, 'misordered request')
            current = Counter()
        elif line.startswith(b'DEC '):
            width = int(line.split()[2])
            need(current is not None and width in trace.bounds._STARTUP, 'unexpected decode width')
            current[width] += 1
        elif line.startswith(b'END '):
            need(current and int(line.split()[1]) == seq, 'wrong request end')
            if 1 <= seq <= 22:
                # At MAX_T=8 the only over-width coding window (12) is split into two groups of six.
                groups = current.total()+current[12]
                need(requests[seq]['groups'] == 40*groups and
                     requests[seq]['rows'] == 320*sum(w*v for w, v in current.items()), 'wrong physical coverage')
                logical.update(current)
                strata[int(seq > 16)].update(current)
            seq += 1
            current = None
    need(seq == 24 and current is None, 'incomplete coding stream')
    physical = logical.copy()
    physical[6] += 2*physical.pop(12, 0)
    return dict(logical=dict(logical), physical=dict(physical), strata=list(map(dict, strata)))


def installed(owner):
    for name, pinned in PINS.items():
        need(owner.bind(owner.engine/name) == pinned, 'different packed decoder: '+name)
    owner.bind(Path(__file__).resolve())
    flags, member = owner.recipe(SOURCE)
    obj = owner.sm/member
    ar = down._tool('ar')
    owner.bind(ar)
    raw = owner.call([ar, 'p', owner.sm/'libstrata_kernels.a', obj.name])
    need(owner.bind(obj) == dense.STOCK['native_mmvq'][1] == hashlib.sha256(raw).hexdigest() and
         '--use_fast_math' in flags and '-DSTRATA_VERIFY_MAX_T=8' in flags, 'different installed packed path')
    return obj, flags[:-4]


def fragments(rows):
    lanes = {32 if r['k'] >= 2048 else 16 if r['k'] >= 1024 else 8 for r in rows if r['format'] == 'Q8_0'}
    need(lanes, 'empty packed matrix inventory')
    return {f'tpr{t}': f'q8sm606kernelILi6ELi{t}EE' for t in sorted(lanes)}


def check_kernels(kernels, symbols):
    need(kernels.keys() == symbols.keys() and all(symbols[name] in row['symbol'] and
         row['signed_dp4a'] == row['dp4a'] > 0 and row['LDG'] and row['STS'] and row['LDS'] and
         not any(row[v] for v in ('LDL', 'STL', 'STACK', 'LOCAL')) for name, row in kernels.items()),
         'ambiguous or spilling packed SM86 T6 implementation')


def census(run, capture):
    owner = Build(run, 'packed-census', 59)
    guard.private(capture, run.parent, 49)
    record = replay_campaign(capture, EVIDENCE, JOURNAL)
    need(record['kind'] == guard.TRACE and record['original_outcome'] == 'completed', 'unreleased capture')
    folder = capture/'comparison'/trace.ARM
    events, log = folder/trace.EVENTS, folder/'engine.log'
    need(owner.bind(events) == record['trace']['events_sha256'] and
         owner.bind(log) == '5e24caa65f3125a75960bbdf973e033c803bc6909dfe5eab34012a9f5f4d94ba', 'changed loader witness')
    with events.open('rb') as stream:
        coding = widths(stream, record['trace']['requests'])
    obj, _ = installed(owner)
    plan = down._json((capture/'plan.json').read_bytes())
    need(guard.digest(plan) == record['plan_sha256'], 'changed pack recipe')
    args = plan['cfg']['args']
    index = Path(args[args.index('--pack')+1])/'index.txt'
    gguf = index.parents[1]/'trunk40.gguf'
    reader = owner.install/'repo/terminal/tools/gguf_reader.py'
    python = Path('/usr/bin/python3')
    owner.bind(python)
    for path in (gguf, index, reader):
        st = path.stat()
        need(plan['inputs'][str(path)]['stamp'] == [str(path.resolve()), st.st_dev, st.st_ino, st.st_size,
                                                   st.st_mtime_ns, st.st_ctime_ns], 'different captured data')
    need(owner.bind(reader) == down.PINS['gguf_reader'] and owner.bind(index) == plan['inputs'][str(index)]['sha'],
         'changed header reader or index')
    header = down._json(owner.call([python, '-I', '-B', '-c', _HEADER, reader, gguf]))
    owner.inputs[str(gguf)] = down._identity(gguf, header_bytes=header[0])
    need(owner.inputs[str(gguf)]['stamp'][3:] == plan['inputs'][str(gguf)]['stamp'][3:], 'changed GGUF during read')
    layout = inventory(index.read_text(), header, gguf.stat().st_size, log.read_text())
    symbols = fragments(layout['shapes'])
    image, sass = sm86.inspect(owner, obj, symbols, 'stock')
    check_kernels(image['kernels'], symbols)
    result = dict(layout=layout, widths=coding, image=image, evidence_sha256=EVIDENCE,
                  header_sha256=owner.inputs[str(gguf)]['sha256'], timed=False, deployment=False)
    owner.seal([sass], result=result)
    return dict(result, build_sha256=down._digest(owner.stage/'build.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('capture', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(census(args.run, args.capture), sort_keys=True, allow_nan=False))
