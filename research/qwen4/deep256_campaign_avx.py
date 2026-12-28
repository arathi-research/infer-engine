"""Private CPU prefetch experiment; build is offline, measurement requires explicit callbacks."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import signal
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'deep256_campaign_avx.cpp'
LAYOUT_BYTES = 1703936
EXPERTS = 96
ROW_BYTES = sum(range(1, 9)) * (512 + 2048) * 4
PARITY_ONLY_BYTES = EXPERTS * ROW_BYTES
PARITY_BYTES = ROW_BYTES + 12 * (6 + sum(range(1, 9))) * 2048 * 4
WORKING_SET = EXPERTS * LAYOUT_BYTES
RANGE_LENGTHS = (EXPERTS * 557056, EXPERTS * 557056, EXPERTS * 589824)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stamp(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def range_digests(path, offsets):
    """Hash only the three disjoint, frozen 96-expert tensors, without staging them."""
    require(len(offsets) == 3, 'three tensor offsets required')
    hashes = []
    with open(path, 'rb', buffering=0) as f:
        for offset, length in zip(offsets, RANGE_LENGTHS):
            require(type(offset) is int and offset > 0, 'invalid tensor offset')
            f.seek(offset)
            h = hashlib.sha256()
            remaining = length
            while remaining:
                data = f.read(min(remaining, 1 << 20))
                require(data, 'short pack range')
                h.update(data)
                remaining -= len(data)
            hashes.append(h.hexdigest())
    return hashes


def parity_equal(reference, candidate, expected_bytes=PARITY_BYTES):
    """Compare every native byte, rejecting truncated or extended outputs."""
    if Path(reference).stat().st_size != expected_bytes or Path(candidate).stat().st_size != expected_bytes:
        return False
    with open(reference, 'rb') as a, open(candidate, 'rb') as b:
        while True:
            left, right = a.read(1 << 20), b.read(1 << 20)
            if left != right:
                return False
            if not left:
                return True


def check_layout(text, file_size=None):
    """Check every participating layer, including all three separately located ranges."""
    lines = text.splitlines()
    require(lines and re.search(r'\(n_expert 256,', lines[0]) is not None, 'unsupported expert count')
    layers, all_ranges = [], []
    for line in lines:
        if not line or line.startswith('#'):
            continue
        columns = line.split()
        require(len(columns) == 8 and all(x.isdecimal() for x in columns), 'unsupported layout row')
        layer, gu, down, offset, size, gate, up, dn = map(int, columns)
        require((gu, down, size) == (23, 12, LAYOUT_BYTES), 'unsupported expert format')
        require(offset == layer * 256 * size and min(gate, up, dn) > 0, 'bad layout offsets')
        ranges = sorted((p, p + 256 * n) for p, n in ((gate, 557056), (up, 557056), (dn, 589824)))
        require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), 'overlapping tensor ranges')
        if file_size is not None:
            require(all(end <= file_size for _, end in ranges), 'tensor range outside pack')
        all_ranges.extend(ranges)
        layers.append(layer)
    require(layers and layers == list(range(len(layers))), 'incomplete or unordered layers')
    all_ranges.sort()
    require(all(a[1] <= b[0] for a, b in zip(all_ranges, all_ranges[1:])), 'overlapping layer ranges')
    return len(layers)


def _run_dir(run):
    run = Path(run)
    root = Path(os.environ['INFER_DATA_DIR']).resolve(strict=True) / 'qwen4-trial' / 'optimization'
    require(run.is_absolute() and run == run.resolve(strict=True) and run.parent == root and
            re.fullmatch(r'public-[1-9][0-9]*-[A-Za-z0-9]{8}', run.name) and
            run.is_dir() and run.stat().st_uid == os.getuid() and os.getuid() != 0 and
            run.stat().st_mode & 0o777 == 0o700, 'invalid private run')
    return run


def _sandbox(stage):
    return ['bwrap', '--die-with-parent', '--unshare-net', '--unshare-pid', '--ro-bind', '/', '/',
            '--dev', '/dev', '--proc', '/proc', '--bind', str(stage), str(stage)]


def build(run, *, layouts):
    """Build once in a new private subdirectory; no benchmark or GPU is started.

    layouts is the complete frozen sequence of (native_experts.txt, GGUF) pairs.
    The returned manifest contains private paths and must not be published.
    """
    run = _run_dir(run)
    require(len(layouts) == 1, 'expected one verified expert pack')
    root = Path(os.environ['INFER_DATA_DIR']).resolve(strict=True) / 'qwen4-trial' / 'strata'
    engine = root / 'repo/engine'
    sm = root / 'build/sm86'
    helpfix = root / 'build/helpfix/strata'
    stage = run / 'avx-native'
    stage.mkdir(mode=0o700)
    require(shutil.disk_usage(stage).free >= (16 << 30) + (350 << 20), 'disk reserve')
    pairs = [(Path(layout).resolve(strict=True), Path(pack).resolve(strict=True)) for layout, pack in layouts]
    layouts = [layout for layout, _ in pairs]
    require(len(set(layouts)) == len(layouts), 'duplicate layouts')
    packs = {str(pack): stamp(pack) for _, pack in pairs}
    layer_counts = [check_layout(layout.read_text(), pack.stat().st_size) for layout, pack in pairs]
    first_layout, first_pack = pairs[0]
    require(layer_counts == [40] and digest(first_layout) ==
            'ea65c16d11160ec76664f2140147219eb1bbd99dfe350818f7c8d9c7a75e9713', 'unverified native layout')
    first_row = next(line for line in first_layout.read_text().splitlines() if line and not line.startswith('#'))
    offsets = [int(value) for value in first_row.split()[5:8]]
    frozen_ranges = range_digests(first_pack, offsets)
    require(stamp(first_pack) == packs[str(first_pack)], 'pack changed while hashing')
    db = sm / 'compile_commands.json'
    source = engine / 'src/kernels/cpu/iq_avx2.cpp'
    records = [r for r in json.loads(db.read_text()) if r['file'] == str(source)]
    require(len(records) == 1 and Path(records[0]['directory']) == sm, 'compiler recipe')
    row = records[0]
    cc = shlex.split(row['command'])
    require(cc[0] == '/usr/bin/g++' and cc[-4:] == ['-o', row['output'], '-c', str(source)] and
            '-DSTRATA_AVXVNNI=1' in cc and '-mavx2' in cc, 'unsupported compiler recipe')
    obj = sm / row['output']
    cpu, quant = sm / 'libstrata_kernels_cpu.a', sm / 'libstrata_quant.a'
    require(helpfix.is_file(), 'missing helpfix binary')
    ninja = root / 'build/tools/bin/ninja'
    generate = root / 'build/helpfix/generate.o'
    from deep256_iq4_native import PINS
    inputs = [SOURCE, Path(__file__).resolve(), db, source, obj, cpu, quant, helpfix, generate, ninja,
              Path('/usr/bin/g++').resolve(), Path('/usr/bin/ar'), Path('/usr/bin/bwrap'), *layouts,
              *[path for path in PINS if path.is_relative_to(root)]]
    stamps = {str(p): stamp(p) for p in inputs}
    initial = {str(p): digest(p) for p in inputs}
    require(all(stamp(p) == s for p, s in stamps.items()), 'input changed while hashing')
    require(all(initial[str(path)] == expected for path, expected in PINS.items() if path.is_relative_to(root))
            and initial[str(cpu)] == '201afa646b8e36857dfefa0e44aea41ffb47f49f19914ffcd11a19c793aa7f33'
            and initial[str(quant)] == 'c064ebbe2129c119ec8e508d48c7f68ccdf71ce1f9c710cc9da1f0957c73577b',
            'unrecognized native inputs')
    env = dict(PATH='/usr/bin:/bin', HOME=str(stage), TMPDIR=str(stage), LC_ALL='C',
               CUDA_VISIBLE_DEVICES='', CCACHE_DISABLE='1')
    prefix = ['taskset', '-c', str(max(os.sched_getaffinity(0))), 'nice', '-n', '19',
              'ionice', '-c', '3'] + _sandbox(stage)
    def call(args):
        return subprocess.check_output(prefix + list(map(str, args)), cwd=sm, env=env)
    dep_output = call(cc[:-4] + ['-M', str(SOURCE)]).decode().replace('\\\n', ' ')
    require(':' in dep_output, 'compiler dependency output')
    dependencies = [Path(p) if Path(p).is_absolute() else sm / p
                    for p in shlex.split(dep_output.split(':', 1)[1])]
    require(dependencies, 'missing compiler dependencies')
    for path in dependencies:
        path = path.resolve(strict=True)
        if str(path) not in initial:
            stamps[str(path)] = stamp(path)
            initial[str(path)] = digest(path)
            require(stamp(path) == stamps[str(path)], 'dependency changed while hashing')
    lines = call([ninja, '-C', sm, '-t', 'commands', 'strata']).decode().splitlines()
    ld = shlex.split(lines[-1])
    require(ld[:2] == [':', '&&'] and ld[-2:] == ['&&', ':'], 'unsupported link recipe')
    ld = ld[2:-2]
    gen_rows = [r for r in json.loads(db.read_text()) if r['file'] == str(engine / 'src/program/generate.cpp')]
    require(len(gen_rows) == 1 and ld.count(gen_rows[0]['output']) == 1 and
            ld.count('libstrata_kernels_cpu.a') == 1 and ld[ld.index('-o') + 1] == 'strata', 'link inputs')
    ld[ld.index(gen_rows[0]['output'])] = str(generate)
    ld[ld.index('-o') + 1] = str(stage / 'helpfix-check')
    call(ld)
    require(digest(stage / 'helpfix-check') == digest(helpfix), 'helpfix link mismatch')
    (stage / 'helpfix-check').unlink()
    require(hashlib.sha256(call(['ar', 'p', cpu, obj.name])).hexdigest() == digest(obj), 'archive object mismatch')
    stock = stage / 'stock.o'
    call(cc[:-4] + ['-o', str(stock), '-c', str(source)])
    require(digest(stock) == digest(obj), 'source and installed object differ')
    binary = stage / 'avx-probe'
    command = cc[:-4] + ['-o', str(binary), str(SOURCE), str(cpu), str(quant), '-pthread']
    call(command)
    binary.chmod(0o500)
    symbols = call(['nm', '--defined-only', '-C', binary]).decode()
    require(all('strata::kernels::cpu::'+name in symbols for name in
                ('iq256_gu_rows(', 'native_gu_mt_min(', 'ExpertPool::run_split_multi_native(')),
            'missing native pool or IQ symbols')
    require(all(digest(p) == h for p, h in initial.items()), 'build input drift')
    require(all(stamp(p) == s for p, s in packs.items()), 'pack drift')
    require(all(stamp(p) == s for p, s in stamps.items()), 'build input identity drift')
    manifest = {'inputs': initial, 'input_stamps': stamps, 'packs': packs, 'binary': digest(binary),
                'binary_stamp': stamp(binary), 'selected_pack': str(first_pack), 'offsets': offsets,
                'range_sha256': frozen_ranges, 'layer_counts': layer_counts, 'command': command, 'stage': str(stage)}
    data = json.dumps(manifest, sort_keys=True, indent=2).encode() + b'\n'
    with open(stage / 'build.json', 'xb') as f:
        f.write(data)
    os.chmod(stage / 'build.json', 0o400)
    return manifest


def cache_size(cache_root, cpus):
    """Return the largest observed last-level data/unified cache; fail on unknown."""
    sizes = []
    for cpu in cpus:
        entries = list((Path(cache_root) / f'cpu{cpu}' / 'cache').glob('index*'))
        require(entries, 'cache topology unavailable')
        candidates = []
        for entry in entries:
            kind = (entry / 'type').read_text().strip()
            if kind not in ('Data', 'Unified'):
                continue
            level = int((entry / 'level').read_text())
            match = re.fullmatch(r'([1-9][0-9]*)([KMG])', (entry / 'size').read_text().strip())
            require(match is not None, 'invalid cache size')
            candidates.append((level, int(match[1]) * {'K': 1024, 'M': 1024**2, 'G': 1024**3}[match[2]]))
        require(candidates, 'no data cache')
        top = max(level for level, _ in candidates)
        sizes.extend(size for level, size in candidates if level == top)
    require(sizes, 'no CPU affinity')
    return max(sizes)


def _ratio(rows):
    a, b, c = (statistics.median(r[i] for r in rows) for i in range(3))
    return min(a, c) / b, max(a, c) / min(a, c)


def decide(triplets):
    """Score VNNI triplets: 0=cold mix, 1..8=widths, 9=warm mix."""
    require(len(triplets) == 17, 'expected 17 triplets')
    for triple in triplets:
        require(len(triple) == 3 and all(len(arm) == 10 for arm in triple), 'incomplete bracket')
        require(all(type(x) in (int, float) and math.isfinite(x) and x > 0
                    for arm in triple for x in arm), 'invalid time')
    grouped = [[tuple(arm[k] for arm in triple) for triple in triplets] for k in range(10)]
    ratio, drift = _ratio(grouped[0])
    rng = random.Random(173)
    boots = sorted(_ratio([rng.choice(grouped[0]) for _ in range(17)])[0] for _ in range(10000))
    ci = (boots[249], boots[9749])
    secondary = [_ratio(rows)[0] for rows in grouped[1:]]
    passed = ratio >= 1 / .95 and ratio > drift and ci[0] > 1 and all(r >= 1 / 1.03 for r in secondary)
    return {'passed': passed, 'ratio': ratio, 'drift': drift, 'ci95': ci, 'secondary_ratios': secondary}


def _execute(run, *, idle, cancelled, validation):
    run = _run_dir(run)
    require(callable(idle) and callable(cancelled), 'owner callbacks required')
    stage = run / 'avx-native'
    require(stage == stage.resolve(strict=True) and stage.is_dir() and
            stage.stat().st_uid == os.getuid() and stage.stat().st_mode & 0o777 == 0o700,
            'invalid private build directory')
    manifest = json.loads((stage / 'build.json').read_text())
    binary = stage / 'avx-probe'
    pack = manifest['selected_pack']

    def verify(full=False):
        require(manifest['stage'] == str(stage) and
                all(stamp(p) == s for p, s in manifest['input_stamps'].items()) and
                all(stamp(p) == s for p, s in manifest['packs'].items()) and
                stamp(binary) == manifest['binary_stamp'], 'build input identity drift')
        if full:
            require(all(digest(p) == h for p, h in manifest['inputs'].items()) and
                    digest(binary) == manifest['binary'], 'build content drift')
            require(all(stamp(p) == s for p, s in manifest['input_stamps'].items()) and
                    stamp(binary) == manifest['binary_stamp'], 'input changed during verification')

    def permission():
        require(not cancelled() and idle(), 'owner cancelled or host busy')

    permission()
    verify(full=True)
    llc = cache_size('/sys/devices/system/cpu', os.sched_getaffinity(0))
    if not validation:
        require(WORKING_SET > llc, 'working set does not exceed last-level cache')
    label = 'validation' if validation else 'measure'
    fd = os.open(stage / (label + '.jsonl'), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    rows, parity, references = {}, {}, {}
    placement = None
    try:
        # Separate processes are necessary: prefetch distance is cached on first use.
        for isa, count, mode in (('avx2', 1, 'parity'),
                                 ('vnni', 1 if validation else 17,
                                  'parity' if validation else 'timing')):
            rows[isa] = []
            for i in range(count):
                triple = []
                for arm in ('a1', 'b', 'a2'):
                    permission()
                    verify()
                    if i == 0 and arm == 'a1':
                        require(range_digests(pack, manifest['offsets']) == manifest['range_sha256'],
                                'pack range content drift')
                        verify()
                        permission()
                    parity_file = stage / f'{label}-{isa}-{i}-{arm}.bin'
                    env = dict(PATH='/usr/bin:/bin', HOME=str(stage), TMPDIR=str(stage), LC_ALL='C',
                               CUDA_VISIBLE_DEVICES='')
                    if isa == 'avx2':
                        env['STRATA_NO_AVXVNNI'] = '1'
                    if arm == 'b':
                        env['STRATA_IQ_PREFETCH'] = '0'
                    cmd = _sandbox(stage) + [str(binary), isa, str(parity_file), mode,
                                             pack, *map(str, manifest['offsets'])]
                    proc = subprocess.Popen(cmd, cwd=stage, env=env, stdout=subprocess.PIPE,
                                            stderr=subprocess.PIPE, start_new_session=True)
                    try:
                        while True:
                            try:
                                stdout, stderr = proc.communicate(timeout=0.5)
                                break
                            except subprocess.TimeoutExpired:
                                permission()
                    except BaseException:
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            proc.communicate(timeout=2)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            proc.communicate()
                        raise
                    permission()
                    verify()
                    require(proc.returncode == 0, 'native process failed: ' + stderr.decode(errors='replace')[-1000:])
                    item = json.loads(stdout)
                    require(item['workers'] == 13 and len(item['placement']) == 14 and
                            item['working_set'] == WORKING_SET and
                            len(item['times']) == (10 if mode == 'timing' else 0), 'bad native evidence')
                    size = PARITY_BYTES if mode == 'timing' else PARITY_ONLY_BYTES
                    require(parity_file.stat().st_size == size, 'incomplete parity')
                    signature = digest(parity_file)
                    reference = references.setdefault(isa, parity_file)
                    if reference != parity_file:
                        require(parity_equal(reference, parity_file, size), 'exact parity failed')
                    require(parity.setdefault(isa, signature) == signature, 'parity digest changed')
                    require(placement is None or placement == item['placement'], 'affinity changed')
                    placement = item['placement']
                    triple.append(item['times'])
                    record = {'isa': isa, 'triplet': i, 'arm': arm, 'native': item, 'parity': signature}
                    os.write(fd, (json.dumps(record, sort_keys=True) + '\n').encode())
                    os.fsync(fd)
                    if parity_file != reference:
                        parity_file.unlink()
                rows[isa].append(triple)
        verify(full=True)
        decision = None if validation else decide(rows['vnni'])
        result = {'triplets': rows, 'parity': parity, 'placement': placement, 'llc_bytes': llc,
                  'decision': decision, 'serving_eligible': bool(decision and decision['passed'])}
        os.write(fd, (json.dumps({'final': result}, sort_keys=True) + '\n').encode())
        os.fsync(fd)
        return result
    finally:
        os.close(fd)


def validate(run, *, idle, cancelled):
    """One premeasurement validation: separate-process AVX2 and VNNI parity triplets, no clocks."""
    return _execute(run, idle=idle, cancelled=cancelled, validation=True)


def experiment(run, *, idle, cancelled):
    """One AVX2 parity triplet and 17 VNNI timing triplets; callbacks own admission and cancellation."""
    return _execute(run, idle=idle, cancelled=cancelled, validation=False)


def prepare(run, track, fixtures):
    from deep256_campaign import tasks
    require(track == 'avx-prefetch', 'wrong native experiment')
    stage = run/'avx-native'
    build_info = json.loads((stage/'build.json').read_text())
    parity = json.loads((stage/'validation.jsonl').read_text().splitlines()[-1])['final']
    require(set(parity['parity']) == {'avx2', 'vnni'} and build_info['layer_counts'] == [40] and
            digest(stage/'avx-probe') == build_info['binary'], 'missing verified AVX build or parity')
    # The unprofiled release emits hit counts, not CPU group widths. Cache
    # misses alone cannot prove use of the T>=2 prefetch branch.
    return dict(profile='SOLO', order=['a1', 'b', 'a2'], triplets=17, widths=list(range(1, 9)),
                mixed=[2, 3, 4], workers=13, host_core='first', mt_min=2, seed=173,
                intervention={'STRATA_IQ_PREFETCH': '0'}, probe=build_info['binary'],
                primary='vnni_pooled_seconds', prewarm=32, iterations=128, working_set=WORKING_SET,
                tasks=[task.name for task in tasks()], minimum_s=0, arm_s=0,
                serving_exposure='no native CPU group widths on unprofiled stock')


def idle():
    import deep256_host as h
    # The CPU probe never removes public access or holds an exclusive switch
    # lease. A new user, non-idle slot or rising pressure cancels the probe.
    h.clients()
    return quiet(h)


def quiet(h):
    if not h.idle(h.request(8080, '/slots', h.live_key(), timeout=2)):
        return False
    for name, limit in [('cpu', 10.), ('memory', 1.)]:
        some = Path('/proc/pressure', name).read_text().splitlines()[0]
        if float(some.split('avg10=')[1].split()[0]) >= limit:
            return False
    return True


def execute(window, fixtures, validate_inputs):
    import deep256_host as h
    import deep256_campaign_window as owner
    from run_deep256_repairs import budget

    start = h.now()
    def available():
        budget(start+600)
        window.lane.check(idle=True)
        return idle()

    owner.operator()
    with h.guard.locks(shared_switch=True):
        window.lane.check(idle=True)
        before, generation = h.admit()
        h.attest(before, window.plan['cfg'], window.plan['binary'], profile=window.profile)
        validate_inputs()
        require(available(), 'stock busy before CPU timing')
        window.work.mkdir()
        result = experiment(window.run, idle=available, cancelled=h.cancelled.is_set)
        after, final = h.admit()
        h.attest(after, window.plan['cfg'], window.plan['binary'], profile=window.profile)
        require(generation == final, 'changed serving generation')
    owner.operator()
    h.save(window.work/'verified.json', dict(owner=final, restarted=False, idle=True))
    evidence = window.run/'avx-native/measure.jsonl'
    decision = decide(result['triplets']['vnni'])
    return dict(micro=decision, evidence_sha256=digest(evidence), elapsed_s=h.now()-start,
                serving=False, reason=window.plan['spec']['serving_exposure'] if decision['passed']
                else 'native speed or regression gate failed')
