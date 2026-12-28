"""One CPU-only K512 down-projection bracket; no serving configuration changes."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess

import deep256_campaign_avx as avx
import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_matrix_shapes import write
from deep256_native_build import Build
from deep256_panel import need
import deep256_single_overlay as single
import deep256_vnni_build as generic

TRACK = 'vnni-single'
CORES = {0: 'P', 16: 'E'}
EXE = 'single-probe'
SOURCE = 'src/quant/x86/dot_avx2.cpp'
ORDER = [(mode, core) for mode in ('check', 'measure') for core in CORES]


def disassembly(text):
    """Check the actual three selected functions in the linked probe, not just compiler flags."""
    roles = {'opt': 'stock', 'vnni': 'generic', 'vnni_k512': 'specialized'}
    selected, active = {}, None
    for line in text.splitlines():
        if m := re.fullmatch(r'[0-9a-f]+ <(.*)>:', line):
            name = m[1].partition('(')[0]
            prefix = 'strata::quant::avx2::dot_q4_K_q8_K_'
            active = roles.get(name[len(prefix):]) if name.startswith(prefix) else None
            if active:
                need(active not in selected, 'ambiguous dot target')
                selected[active] = Counter()
        elif active and (m := re.match(r'^\s*[0-9a-f]+:\s+([0-9a-f]{2})\s+.*?\t(?:\{(?:vex|evex)\}\s+)?(\w+)\s*(.*)', line)):
            prefix, op, args = m.groups()
            need(prefix != '62' and 'zmm' not in args, 'EVEX in selected dot')
            if op.startswith('vpdp'):
                need(op == 'vpdpwssd' and prefix == 'c4' and 'ymm' in args and active != 'stock',
                     'unexpected integer dot encoding')
            if op in ('vpdpwssd', 'vpmaddubsw') or op.startswith('vfmadd'):
                selected[active][op] += 1
    need(set(selected) == set(roles.values()) and all(row['vpmaddubsw'] and any(k.startswith('vfmadd') for k in row)
         for row in selected.values()) and selected['generic']['vpdpwssd'] and selected['specialized']['vpdpwssd'] == 16,
         'missing dot, FMA or two-block specialization')
    return selected


def _compile(owner, probe, *, driver_flags=None, extra_link=()):
    owner.reproduce()
    stage = owner.stage
    archive = owner.sm/'libstrata_quant.a'
    original = owner.engine/SOURCE
    flags, installed = owner.recipe(SOURCE)
    need(owner.bind(archive) == 'c064ebbe2129c119ec8e508d48c7f68ccdf71ce1f9c710cc9da1f0957c73577b' and
         owner.bind(original) == '770220492a2476af0c8cdd8e738f55c83dc9c30b18b0506278f13553c406f30b' and
         '-mavx2' in flags and '-mfma' in flags and not any('avx512' in x or 'avxvnni' in x for x in flags),
         'unapproved quant library or ISA')
    ar, dump = down._tool('ar'), down._tool('objdump')
    for path in (ar, dump, probe, __file__, single.__file__, generic.__file__, avx.__file__):
        owner.bind(Path(path).resolve())
    stock = stage/'stock.o'
    owner.compile(flags[:-4], original, stock)
    member = owner.call([ar, 'p', archive, Path(installed).name])
    need(down._digest(stock) == owner.bind(owner.sm/installed) == hashlib.sha256(member).hexdigest(),
         'stock object not reproduced')
    source, obj = stage/'dot_avx2.cpp', stage/'single.o'
    source.write_text(single.make_source(original.read_text()))
    owner.compile([*flags[:-4], '-iquote', original.parent], source, obj)
    driver, exe, asm = stage/'probe.o', stage/EXE, stage/'linked.asm'
    owner.compile([*(driver_flags or flags[:-4]), '-ffp-contract=off', '-fno-fast-math'], probe, driver)
    owner.call([flags[0], '-o', exe, driver, obj, *extra_link, archive, '-pthread'])
    owner.call([dump, '-drwC', '-Mintel', exe], output=asm)
    sites = disassembly(asm.read_text())
    files = [source, obj, stock, driver, exe, asm]
    for path in files:
        path.chmod(0o500 if path == exe else 0o400)
    return files, sites


def _pack(owner):
    pack = owner.stage.parents[3]/'models/Qwen4-35B-A3B-UD-IQ4_XS/strata-q4_lite/trunk40.gguf'
    layout = pack.parent/'pack-trunk40/native_experts.txt'
    text = layout.read_text()
    need(owner.bind(layout) == down.PINS['native_layout'] and avx.check_layout(text, pack.stat().st_size) == 40,
         'wrong Q4_K pack geometry')
    return pack, [list(map(int, row.split()[5:])) for row in text.splitlines() if row and row[0] != '#']


def build(run):
    owner = Build(run, TRACK, 61)
    files, sites = _compile(owner, Path(__file__).resolve().with_name('deep256_single.cpp'))
    pack, layers = _pack(owner)
    stamp = avx.stamp(pack)
    bases = layers[0]
    ranges = avx.range_digests(pack, bases)
    need(avx.stamp(pack) == stamp, 'changing pack')
    owner.seal(files, pack=str(pack), ranges=ranges, bases=bases, pack_stamp=stamp, sites=sites)
    return dict(build_sha256=down._digest(owner.stage/'build.json'), sites=sites, binary=down._digest(owner.stage/EXE))


def validate(row, mode, core, llc):
    expected = dict(core=core, kind=CORES[core], checked_rows=96*2048, synthetic_rows=128, parity=True,
                    nonzero_matrices=96, working_set_bytes=avx.RANGE_LENGTHS[2], llc_bytes=llc)
    need(down._exact({k: v for k, v in row.items() if k not in ('warm', 'rotating')}, expected) and
         589824 < llc < avx.RANGE_LENGTHS[2], 'unverified placement, working set or parity')
    for name in ('warm', 'rotating'):
        rows = row[name]
        need(type(rows) is list and len(rows) == (17 if mode == 'measure' else 0) and all(
            type(vals) is list and len(vals) == 5 and all(down._positive(x) for x in vals) for vals in rows),
            'invalid or partial S/G/B/G/S bracket')


def score(rows, llc):
    need(len(rows) == len(ORDER), 'both parity and timing frames required')
    for row, (mode, core) in zip(rows, ORDER, strict=True):
        validate(row, mode, core, llc)
    results, failures = {}, []
    for row in rows[2:]:
        for name in ('warm', 'rotating'):
            key = row['kind']+'_'+name
            results[key] = {}
            for i, control in enumerate(('stock', 'generic')):
                triples = [(r[i], r[2], r[4-i]) for r in row[name]]
                medians, ratio, drift = down._ratios(triples)
                report = dict(ns_per_row=list(medians), ratio=ratio, drift=drift)
                if key == 'P_rotating':
                    report['ci95'] = down._paired_interval(triples)
                    passed = ratio >= 1/.95 and ratio > drift and report['ci95'][0] > 1
                else:
                    passed = ratio >= 1/1.03
                if not passed:
                    failures.append(key+':'+control)
                results[key][control] = report
    return dict(comparisons=results, failures=failures, passed=not failures, deployment=False)


def counters(cores=CORES):
    with Path('/proc/vmstat').open() as stream:
        values = {k: int(v) for k, v in map(str.split, stream) if k in ('pswpin', 'pswpout', 'oom_kill')}
    need(len(values) == 3, 'missing host paging counters')
    for core in cores:
        for name in ('core_throttle_count', 'package_throttle_count'):
            values[f'{core}:{name}'] = int(Path(f'/sys/devices/system/cpu/cpu{core}/thermal_throttle', name).read_text())
    return values


def _invoke(stage, pack, argument, mode, core, idle):
    cmd = [*avx._sandbox(stage), stage/EXE, mode, pack, argument]
    if core is not None:  # The native pool chooses and verifies its own placement.
        cmd.append(str(core))
    env = dict(PATH='/usr/bin:/bin', LC_ALL='C', HOME=str(stage), TMPDIR=str(stage), CUDA_VISIBLE_DEVICES='')
    with subprocess.Popen(cmd, cwd=stage, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as proc:
        try:
            while True:
                try:
                    raw, error = proc.communicate(timeout=.25)
                    break
                except subprocess.TimeoutExpired:
                    idle()
        except BaseException:
            if proc.poll() is None:
                proc.kill()  # bwrap --die-with-parent terminates its isolated PID namespace
            raise
    need(proc.returncode == 0, 'native probe failed: '+error.decode(errors='replace')[-512:])
    limit = 65536 if core is None else 16384
    need(raw.endswith(b'\n') and raw.count(b'\n') == 1 and len(raw) < limit, 'bad probe framing')
    return down._json(raw)


def _measure(run, digest, *, issue, track, inputs, check, decide, order=ORDER,
             timeout=90, invoke=None, evidence=None, temperature=None, check_idle=avx.idle, isolated=False):
    """Run one non-resumable bracket under the same foreground and thermal guards."""
    import deep256_campaign_window as window
    import deep256_host as h

    guard.private(run, h.D, issue)
    stage = run/track
    path = stage/'build.json'
    guard.owned(path, mode=0o400)
    need(down._digest(path) == digest and not os.environ.get('CUDA_VISIBLE_DEVICES'), 'unapproved CPU build')
    manifest = down._json(path.read_bytes())
    need(manifest['track'] == track and manifest['engine_sha256'] == down.PINS['helpfix'], 'wrong CPU experiment')
    pack = Path(manifest['pack'])

    def verify():
        down.verify_build(manifest)
        need(avx.stamp(pack) == manifest['pack_stamp'], 'changed pack')
        argument = inputs(stage, pack, manifest)
        need(avx.stamp(pack) == manifest['pack_stamp'], 'changing pack')
        return argument

    argument = verify()
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda *_: h.cancelled.set())
    lane = guard.Lane(h.coord, run, h.MODEL)
    allowed = os.sched_getaffinity(0)
    llc = avx.cache_size('/sys/devices/system/cpu', allowed)
    monitored = allowed if any(core is None for _, core in order) else CORES
    need(set(CORES) <= allowed and 589824 < llc < avx.RANGE_LENGTHS[2], 'wrong core set or cache')
    cfg = h.control()
    packages = [p for p in Path('/sys/class/hwmon').glob('hwmon*/temp1_label')
                if p.read_text().strip() == 'Package id 0' and (p.parent/'name').read_text().strip() == 'coretemp']
    need(len(packages) == 1, 'missing or ambiguous CPU package sensor')
    sensor = packages[0].parent
    limit = int((sensor/'temp1_max').read_text())
    if temperature is not None:
        limit = min(limit, 80000)
    def owner(*, returning=False):
        row, generation = h.admit(returning=returning)
        h.attest(row, cfg, down.PINS['helpfix'], profile=window.Profile.SOLO)
        return generation
    def idle():
        lane.check(idle=True)
        need(guard.clock() < deadline and not h.cancelled.is_set() and check_idle(), 'busy host, timeout or cancellation')
        raw_temperature = (sensor/'temp1_input').read_text().strip()
        if temperature is not None:
            temperature(stage, 'guard', raw_temperature, limit)
        reading = int(raw_temperature)
        need(0 < reading < limit, 'CPU outside package temperature limit')
        need(counters(monitored) == initial and avx.stamp(pack) == manifest['pack_stamp'],
             'paging, throttling or pack change')
        need(down._stat(stage/EXE) == manifest['outputs'][str(stage/EXE)]['stamp'], 'binary changed')

    def during():
        if isolated:
            h._router_closed()
        idle()

    rows = []
    samples = stage/'samples.jsonl'
    window.operator()
    if isolated:
        import deep256_isolation as isolation
        need(issue == 83 and track == 'pool-isolated' and check_idle is avx.idle,
             'unsupported isolated CPU comparison')
    pollers = isolation.suspend(h, run, stage) if isolated else nullcontext()
    with pollers, h.guard.locks(shared_switch=not isolated):
        generation = owner()
        deadline, initial = guard.clock()+timeout, counters(monitored)
        idle()
        router = isolation.pool_window(h, stage, digest, generation) if isolated else nullcontext()
        with router, samples.open('xb') as journal:
            for mode, core in order:
                during()
                row = (_invoke(stage, pack, argument, mode, core, during) if invoke is None else
                       invoke(stage, pack, argument, mode, core, during, sensor, limit, deadline))
                journal.write((json.dumps(row, sort_keys=True)+'\n').encode())
                journal.flush()
                os.fsync(journal.fileno())
                during()
                check(row, mode, core, llc, manifest)
                rows.append(row)
            os.fchmod(journal.fileno(), 0o400)
        actual = owner(returning=isolated)
        need(actual == generation, 'serving generation changed')
        idle()
        if isolated:
            h.save(stage/'pool-return.json', dict(at=guard.clock(), owner=actual))
    window.operator()
    verify()
    decision = dict(decide(rows, llc, manifest), llc_bytes=llc, build_sha256=digest, samples_sha256=avx.digest(samples),
                    generation_unchanged=True, throttling_and_paging_unchanged=True)
    if evidence is not None:
        decision.update(evidence(stage))
    if isolated:
        decision['isolation_sha256'] = isolation.pool_proof(stage, digest)
    write(stage/'decision.json', (json.dumps(decision, sort_keys=True)+'\n').encode())
    return decision


def _replay(run, digest, *, issue, track, decide, isolated=False):
    guard.private(run, Path(os.environ['INFER_DATA_DIR'])/'qwen4-trial/optimization', issue)
    stage = run/track
    manifest, samples, report = (stage/name for name in ('build.json', 'samples.jsonl', 'decision.json'))
    for path in (manifest, samples, report):
        guard.owned(path, mode=0o400)
    need(down._digest(report) == digest, 'changed decision')
    result = down._json(report.read_bytes())
    need(result['build_sha256'] == down._digest(manifest) and result['samples_sha256'] == down._digest(samples),
         'changed evidence')
    if isolated:
        import deep256_isolation as isolation
        need(isolation.pool_proof(stage, result['build_sha256']) == result['isolation_sha256'],
             'changed isolation evidence')
    build = down._json(manifest.read_bytes())
    need(build['track'] == track and build['engine_sha256'] == down.PINS['helpfix'], 'wrong CPU experiment')
    down.verify_build(build)
    computed = decide([down._json(line) for line in samples.read_bytes().splitlines()], result['llc_bytes'], build)
    need(down._exact(computed, {k: result[k] for k in computed}), 'decision replay mismatch')
    return result


def _decide(rows, llc, manifest):
    return score(rows, llc)


def experiment(run, digest):
    def inputs(stage, pack, manifest):
        need(avx.range_digests(pack, manifest['bases']) == manifest['ranges'], 'changed pack ranges')
        return str(manifest['bases'][2])

    return _measure(run, digest, issue=61, track=TRACK, inputs=inputs, decide=_decide,
                    check=lambda row, mode, core, llc, manifest: validate(row, mode, core, llc))


def replay(run, digest):
    return _replay(run, digest, issue=61, track=TRACK, decide=_decide)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'measure', 'replay'))
    parser.add_argument('run', type=Path)
    parser.add_argument('--sha256', help='required build digest for measure, decision digest for replay')
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'build':
        report = build(args.run)
    else:
        report = (experiment if args.action == 'measure' else replay)(args.run, args.sha256)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
