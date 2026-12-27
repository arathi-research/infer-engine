"""CPU-only, native Q4_K down-projection study; no GPU reservation or serving change."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time

import deep256_campaign_avx as avx
import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_matrix_shapes as shapes
from deep256_native_build import Build
from deep256_panel import need
import deep256_vnni_build as overlay

HERE = Path(__file__).resolve().parent
PROBE = HERE/'deep256_vnni_down.cpp'
TRACK = 'vnni-down'
ARMS = ('stock', 'candidate', 'stock')
CHECKS = [('stock', {}), ('candidate', {}), ('counts', {}),
          ('candidate', {'STRATA_NO_AVXVNNI': '1'}), ('candidate', {'STRATA_FORCE_ISA': 'avx2'})]
SYMBOL = 'strata::quant::avx2::dot_q4_K_q8_K_'


def disassembly(text, *, candidate):
    """Only nonsaturating YMM word dots are allowed, and only in the two new functions."""
    symbols = {'opt', 'x4_avx2'}
    if candidate:
        symbols |= {'vnni', 'x4_vnni'}
    counts = {}
    current = None
    for line in text.splitlines():
        if m := re.match(r'^[0-9a-f]+ <(.*)>:$', line):
            name = m[1].partition('(')[0]
            current = name.removeprefix(SYMBOL) if name.startswith(SYMBOL) else None
            if current in symbols:
                need(current not in counts, 'duplicate dot symbol')
                counts[current] = dict(dpwssd=0, maddubs=0, fma=0)
        elif current in symbols and (m := re.match(
                r'^\s*[0-9a-f]+:\s+([0-9a-f]{2})\s+.*?\t(?:\{(?:evex|vex)\}\s+)?(\w+)\s*(.*)', line)):
            prefix, op, operands = m.groups()
            need(prefix != '62' and 'zmm' not in operands, 'unexpected EVEX dot path')
            if op.startswith('vpdp'):
                need(current.endswith('vnni') and op == 'vpdpwssd' and prefix == 'c4' and 'ymm' in operands,
                     'wrong instruction, size or target')
                counts[current]['dpwssd'] += 1
            counts[current]['maddubs'] += op == 'vpmaddubsw'
            counts[current]['fma'] += op.startswith('vfmadd')
    need(counts.keys() == symbols and all(v['maddubs'] > 0 and v['fma'] > 0 and
         (v['dpwssd'] > 0) == name.endswith('vnni') for name, v in counts.items()), 'missing selected dot path')
    return counts


def schedule(path):
    header, *rows = path.read_text().splitlines()
    need(header == 'MIX1 128' and len(rows) == 128, 'wrong CPU workload')
    result = []
    for row in rows:
        n, *jobs = map(int, row.split())
        need(n == len(jobs), 'wrong CPU job count')
        result.append(jobs)
    return result


def build(run):
    owner = Build(run, TRACK, 51)
    owner.reproduce()
    stage, sm = owner.stage, owner.sm
    cpu, quant = sm/'libstrata_kernels_cpu.a', sm/'libstrata_quant.a'
    cc, _ = owner.recipe('src/kernels/cpu/iq_avx2.cpp')
    source = owner.engine/'src/quant/x86/dot_avx2.cpp'
    quant_cc, installed = owner.recipe('src/quant/x86/dot_avx2.cpp')
    owner.bind(sm/installed)
    # Bind transitive quant headers as well as the separate native pool probe's dependencies.
    graph = owner.call([*quant_cc[:-4], '-M', '-MT', 'dot', source]).decode().replace('\\\n', '')
    need(graph.startswith('dot:'), 'missing compiler dependency graph')
    for dep in shlex.split(graph[4:]):
        owner.bind(sm/dep)
    need(owner.bind(cpu) == '201afa646b8e36857dfefa0e44aea41ffb47f49f19914ffcd11a19c793aa7f33' and
         owner.bind(quant) == 'c064ebbe2129c119ec8e508d48c7f68ccdf71ce1f9c710cc9da1f0957c73577b' and
         owner.bind(source) == '770220492a2476af0c8cdd8e738f55c83dc9c30b18b0506278f13553c406f30b' and
         '-mavx2' in cc and '-DSTRATA_OWN_CPU_QUANT=1' in cc and '-DSTRATA_AVXVNNI=1' in cc,
         'unrecognized CPU objects or flags')
    python = Path('/usr/bin/python3')
    helper = Path(overlay.__file__).resolve()
    objdump = down._tool('objdump')
    for path in (helper, python, PROBE, Path(__file__).resolve(), objdump, down._tool('ar'),
                 Path(shapes.__file__).resolve(), Path(avx.__file__).resolve(),
                 run/'cpu.mix', run/'gpu.mix', run/'shapes.json'):
        owner.bind(path)
    info = down._json((run/'shapes.json').read_bytes())
    need(info['source_sha256'] == shapes.routes.NATIVE and info['host_planned'] is True and
         all(info['samples'][side]['sha256'] == owner.bind(run/(side+'.mix')) for side in ('cpu', 'gpu')),
         'different schedule selection')
    directory = stage/'overlay'
    directory.mkdir(mode=0o700)
    overlay_info = down._json(owner.call([python, '-I', '-B', helper, owner.engine, sm, directory]))
    need(overlay_info['stock_archive'] == owner.bind(quant), 'changed installed archive')
    obj = stage/'probe.o'
    owner.compile(cc[:-4], PROBE, obj)
    bins = {}
    archives = {'stock': quant, 'candidate': directory/quant.name, 'counts': directory/'counts'/quant.name}
    for name, archive in archives.items():
        exe = stage/name
        owner.call([cc[0], '-o', exe, obj, cpu, archive, '-pthread'])
        exe.chmod(0o500)
        bins[name] = exe
    obj.unlink()
    lowered = {}
    for name, target in [('stock', directory/'stock.o'), ('candidate', directory/'dot_avx2.cpp.o')]:
        asm = stage/(name+'.asm')
        owner.call([objdump, '-drwC', '-Mintel', target], output=asm)
        asm.chmod(0o400)
        lowered[name] = disassembly(asm.read_text(), candidate=name == 'candidate')
    pack = run.parents[2]/'models/Qwen4-35B-A3B-UD-IQ4_XS/strata-q4_lite/trunk40.gguf'
    layout = pack.parent/'pack-trunk40/native_experts.txt'
    text = layout.read_text()
    need(owner.bind(layout) == down.PINS['native_layout'] and avx.check_layout(text, pack.stat().st_size) == 40,
         'wrong native pack layout')
    pack_stamp = avx.stamp(pack)
    first = next(line for line in text.splitlines() if line and not line.startswith('#'))
    bases = [int(x) for x in first.split()[5:8]]
    hashes = avx.range_digests(pack, bases)
    need(avx.stamp(pack) == pack_stamp, 'changing native pack')
    offsets = stage/'offsets'
    rows = [' '.join(str(offset+idx*stride) for offset, stride in
                     zip(bases, (down.GU_BYTES, down.GU_BYTES, down.DOWN_BYTES), strict=True))
            for idx in range(avx.EXPERTS)]
    shapes.write(offsets, ('OFFSETS1 96\n'+'\n'.join(rows)+'\n').encode())
    outputs = [*bins.values(), offsets, *stage.glob('*.asm'), *[p for p in directory.rglob('*') if p.is_file()]]
    for path in outputs:
        if path not in bins.values():
            path.chmod(0o400)
    manifest = owner.seal(outputs, disassembly=lowered, overlay=overlay_info, pack=str(pack), bases=bases,
                          pack_stamp=pack_stamp, ranges=hashes, samples=info['samples']['cpu'])
    return dict(disassembly=lowered, binaries={k: manifest['outputs'][str(p)]['sha256'] for k, p in bins.items()},
                build=owner.bind(stage/'build.json'))


def measurements(row, timed):
    pool = row['pool_secondary']
    down_only = row['down_seconds']
    need(len(pool) == len(down_only) == 2 and all(len(core) == 2 for core in down_only), 'missing CPU variant')
    values = {'mix': row['pool_seconds']}
    for label, variants in zip(('pool', 'P', 'E'), (pool, *down_only), strict=True):
        for order, widths in zip(('warm', 'rotating'), variants, strict=True):
            need(len(widths) == 8, 'incomplete CPU widths')
            for width, value in enumerate(widths, 1):
                values[f'{label}_{order}_t{width}'] = value
    need(all(down._positive(x) and x < 1 if timed else x == 0 for x in values.values()), 'invalid time')
    return values


def score(rows):
    need(len(rows) == 17*3, 'incomplete CPU experiment')
    samples = {}
    for i, record in enumerate(rows):
        need(record['index'] == i//3 and record['arm'] == i%3 and record['name'] == ARMS[i%3] and
             record['native']['selected'] == ('vnni' if i%3 == 1 else 'avx2') and
             record['native']['call_count_checked'] is False,
             'misordered CPU flank')
        for name, value in measurements(record['native'], True).items():
            samples.setdefault(name, [[] for _ in range(17)])[i//3].append(value)
    times = {}
    reasons = []
    for key, values in samples.items():
        mids, ratio, drift = down._ratios(values)
        times[key] = dict(median_us=[1e6*x for x in mids], ratio=ratio, drift=drift,
                          wins=sum(y < min(x, z) for x, y, z in values))
        if key == 'mix':
            lo, hi = down._paired_interval(values)
            times[key]['paired_ci95'] = [lo, hi]
            if ratio < 1/.95:
                reasons.append('time-gain-below-5pct')
            if ratio <= drift:
                reasons.append('gain-not-above-drift')
            if lo <= 1:
                reasons.append('lower-bound-not-above-one')
        elif ratio < 1/1.03:
            reasons.append(key)
    return dict(screen=not reasons, times=times, reasons=reasons, deployment=False)


def _probe(stage, pack, cores, name, env, mode, parity, idle):
    isa = 'avx2' if name == 'stock' or env else 'vnni'
    cmd = [*avx._sandbox(stage), stage/name, isa, mode, parity, pack, stage/'offsets', stage.parent/'cpu.mix',
           *map(str, cores)]
    environment = dict(PATH='/usr/bin:/bin', LC_ALL='C', HOME=str(stage), TMPDIR=str(stage),
                       CUDA_VISIBLE_DEVICES='', **env)
    start = time.monotonic()
    with subprocess.Popen(cmd, cwd=stage, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as proc:
        try:
            while True:
                try:
                    output, err = proc.communicate(timeout=.5)
                    break
                except subprocess.TimeoutExpired:
                    idle()
                    need(time.monotonic()-start < 30, 'CPU process deadline')
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise
    need(proc.returncode == 0, 'native check failed: '+err.decode(errors='replace')[-512:])
    need(len(output) < 65536 and output.count(b'\n') == 1, 'invalid native output')
    row = down._json(output)
    placement = row['placement']
    need(row['selected'] == isa and row['call_count_checked'] is (name == 'counts') and
         row['workers'] == 13 and len(placement) == len(set(placement)) == 14 and
         all(type(x) is int and x in os.sched_getaffinity(0) for x in placement) and
         row['working_set'] == avx.WORKING_SET, 'unverified native dispatch')
    measurements(row, mode == 'timing')
    return row


def experiment(run):
    import deep256_host as h
    import deep256_campaign_window as window
    from run_deep256_repairs import budget

    guard.private(run, h.D, 51)
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda *_: h.cancelled.set())
    stage = run/TRACK
    manifest = down._json((stage/'build.json').read_bytes())
    need(manifest['track'] == TRACK and manifest['engine_sha256'] == down.PINS['helpfix'] and
         not os.environ.get('CUDA_VISIBLE_DEVICES'), 'wrong CPU experiment')
    down.verify_build(manifest)
    pack = Path(manifest['pack'])
    need(avx.stamp(pack) == manifest['pack_stamp'] and
         avx.range_digests(pack, manifest['bases']) == manifest['ranges'], 'different expert data')
    workloads = schedule(run/'cpu.mix')
    cores = (0, 16)  # CPUID 1a on each pinned core must confirm Core and Atom respectively.
    llc = avx.cache_size('/sys/devices/system/cpu', os.sched_getaffinity(0))
    need(llc < avx.WORKING_SET and set(cores) <= os.sched_getaffinity(0), 'unavailable rotating set or cores')
    lane = guard.Lane(h.coord, run, h.MODEL)
    deadline = h.now()+600
    cfg = h.control()

    def idle():
        budget(deadline)
        lane.check(idle=True)
        need(not h.cancelled.is_set() and avx.idle(), 'host occupied, throttled or cancelled')

    def owner():
        row, generation = h.admit()
        h.attest(row, cfg, down.PINS['helpfix'], profile=window.Profile.SOLO)
        return generation

    def counters():
        with Path('/proc/vmstat').open() as stream:
            observed = {k: int(v) for k, v in map(str.split, stream) if k in ('pswpin', 'pswpout', 'oom_kill')}
        need(len(observed) == 3, 'missing host paging counters')
        return observed

    records = []
    hashes, placement = {}, None
    window.operator()
    with h.guard.locks(shared_switch=True):
        idle()
        original = owner()
        before = counters()
        with (stage/'samples.jsonl').open('xb') as journal:
            for mode in ('parity', 'timing'):
                expected = overlay.parity_bytes(workloads, mode == 'timing')
                reference = None
                experiments = CHECKS if mode == 'parity' else [(name, {}) for _ in range(17) for name in ARMS]
                for i, (name, env) in enumerate(experiments):
                    idle()
                    need(counters() == before and avx.stamp(pack) == manifest['pack_stamp'], 'changed host or pack')
                    for path, stamp in manifest['outputs'].items():
                        need(down._stat(Path(path)) == stamp['stamp'], 'probe changed')
                    path = stage/f'{mode}-{i}.bin'
                    row = _probe(stage, pack, cores, name, env, mode, path, idle)
                    idle()
                    need(placement is None or placement == row['placement'], 'position drift')
                    placement = row['placement']
                    need(guard.owned(path, mode=0o600).st_size == expected, 'short parity frame')
                    path.chmod(0o400)
                    sha = avx.digest(path)
                    if reference is None:
                        reference = path
                        hashes[mode] = sha
                    else:
                        need(sha == hashes[mode] and overlay.parity_equal(reference, path, expected), 'parity failed')
                        path.unlink()
                    item = dict(mode=mode, index=i//3, arm=i%3, name=name, env=env, native=row, sha256=sha)
                    if mode == 'timing':
                        records.append(item)
                    journal.write((json.dumps(item, sort_keys=True)+'\n').encode())
                    journal.flush()
                    os.fsync(journal.fileno())
            os.fchmod(journal.fileno(), 0o400)
        down.verify_build(manifest)
        idle()
        need(owner() == original and counters() == before and avx.stamp(pack) == manifest['pack_stamp'] and
             avx.range_digests(pack, manifest['bases']) == manifest['ranges'], 'changed generation, paging or pack')
    window.operator()
    result = dict(score(records), serving=False, idle=True, generation_unchanged=True, llc=llc, frames=hashes,
                  sha256=avx.digest(stage/'samples.jsonl'), build=avx.digest(stage/'build.json'), cores=cores)
    shapes.write(stage/'decision.json', (json.dumps(result, sort_keys=True)+'\n').encode())
    return result


def replay(run):
    guard.private(run, Path(os.environ['INFER_DATA_DIR'])/'qwen4-trial/optimization', 51)
    stage = run/TRACK
    result = down._json((stage/'decision.json').read_bytes())
    samples = stage/'samples.jsonl'
    manifest = down._json((stage/'build.json').read_bytes())
    down.verify_build(manifest)
    need(avx.digest(samples) == result['sha256'] and avx.digest(stage/'build.json') == result['build'] and
         result['idle'] and result['generation_unchanged'] and result['llc'] < avx.WORKING_SET,
         'wrong CPU archive')
    all_rows = [down._json(line) for line in samples.read_bytes().splitlines()]
    validation, data = all_rows[:len(CHECKS)], all_rows[len(CHECKS):]
    for i, ((name, env), row) in enumerate(zip(CHECKS, validation, strict=True)):
        need(row['name'] == name and row['env'] == env and row['index']*3+row['arm'] == i and
             row['native']['selected'] == ('avx2' if env or name == 'stock' else 'vnni') and
             row['native']['call_count_checked'] is (name == 'counts'), 'missing fallback or call-count proof')
        measurements(row['native'], False)
    for mode, rows in (('parity', validation), ('timing', data)):
        path = stage/f'{mode}-0.bin'
        need(guard.owned(path, mode=0o400).st_size == overlay.parity_bytes(schedule(run/'cpu.mix'), mode == 'timing')
             and avx.digest(path) == result['frames'][mode] and all(
                 row['mode'] == mode and row['sha256'] == result['frames'][mode] and
                 row['native']['placement'] == validation[0]['native']['placement'] for row in rows),
             'incomplete parity receipts')
    need(all(result[k] == v for k, v in score(data).items()), 'different CPU decision')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'experiment', 'replay'))
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps({'build': build, 'experiment': experiment, 'replay': replay}[args.action](args.run),
                     sort_keys=True, allow_nan=False))
