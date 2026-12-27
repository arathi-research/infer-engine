"""Offline SM86 down-projection build and evidence gates; this module never launches a device probe.

build(run) returns a private manifest. The owner wraps each entry in probe_order in its
own bounded transient unit, keeping exclusive ownership through drain. Gate phase 2
on phase0_evidence(); feed successful stdout bytes to decide() and retain only the
full-phase digest, not raw synthetic frames.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import stat
from statistics import median
import struct
import subprocess

GEOMETRY = (23, 12, 2048, 512)
SEED = 173
COUNTS = tuple(range(9))
WIDTHS = tuple(range(9))             # 0 = one T2, one T3 and one T4 expert per launch
TRIPLETS = 12
WARMUPS = 32
LAUNCHES = 128
GU_BYTES = 512 * (2048 // 256) * 136
DOWN_BYTES = 2048 * (512 // 256) * 144
BLOB_BYTES = 2 * GU_BYTES + DOWN_BYTES
EXPERTS = 256
LAYERS = 40
TENSOR_NAMES = ('gate', 'up', 'down')
PHASE0_COUNTS = (sum(COUNTS), 0)
ROW_BYTES = GEOMETRY[2] * 4
PAD = 256
PHASE2_MAX_BYTES = 32 << 10
PHASE0_HEADER_MAX_BYTES = 4096
UNIT_PROPERTIES = dict(RuntimeMaxSec='30s', TimeoutStopSec='5s', MemoryMax='1G', MemorySwapMax='0',
                       LimitCORE='0', UMask='0077', KillMode='control-group')
HOST_FLOORS = dict(before_host_bytes=9 << 30, before_vram_mib=4096, after_host_bytes=8 << 30,
                   after_vram_mib=1536)
KERNELS = {'old': 'native_down_kernelILi12EE', 'multi': 'native_down_multi_kernelILi12ELb1ELb0EE'}
FORMAT_SWITCH = {'variable': 'STRATA_KQ_SPLIT', 'candidate_value': '1', 'affected_types': [8, 12, 13],
                 'sites': ['iq_mmvq', 'gu_split', 'launch_gu', 'launch_gu_swiglu', 'launch_down']}
CUDA_SOURCE = 'src/kernels/cuda/iq_kernels.cu'
FIXTURE_SOURCE = 'src/kernels/iq_multi_parity.cpp'
GENERATE_SOURCE = 'src/program/generate.cpp'
DRIVER = Path(__file__).resolve()
PROBE = DRIVER.with_suffix('.cpp')
PINS = {
    'engine_source': 'f4dfa72968311e60c1a4bbe5df75b1d8a4a23d55b30c7b50d5b9e991fdfa7db3',
    'engine_object': 'daf0313e2bf8afce7077fdc1bef4d758d23397ec9a1f915fc9cf6d8ae9bc4365',
    'engine_archive': '339659aed1d37eeb9fee1a334f42280f66213f0c249551a596e5ce9378cc9e32',
    'helpfix': '154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3',
    'helpfix_script': 'b9e6db671e72db526af26ca885342a32665b06cbe85e5129115a2e3ee2c3cf63',
    'helpfix_object': 'd2c4a6716d43d502229d0cecad2f75c833017d50d351787350a4fad505dbe403',
    'compile_db': '7d5e3562ab0d6f7adc915d1944865bc9ec0be1c3203dd72622213117f29fbe47',
    'build_recipe': 'c30aa725dad69dfc19a4f8c96aa2097666b5389f804305f19f35eae2aff61324',
    'ninja': '696f9628a79d9ce50314cf9556d7cd1a1d1ec52b8fd52828f6f9db1719565b67',
    'native_layout': 'ea65c16d11160ec76664f2140147219eb1bbd99dfe350818f7c8d9c7a75e9713',
    'gguf_reader': '9e87f1fc96ddb45cfc4f21b244e552d363ca253f8da90658e3e2674cdbba3f8b',
}


def _need(test, reason):
    if not test:
        raise ValueError(f'cuda-down: {reason}')


def _digest(path, count=None):
    with path.open('rb') as f:
        if count is None:
            return hashlib.file_digest(f, 'sha256').hexdigest()
        digest = hashlib.sha256()
        while count:
            block = f.read(min(count, 1 << 20))
            _need(bool(block), 'short frozen asset header')
            digest.update(block)
            count -= len(block)
        return digest.hexdigest()


def _stat(path):
    st = path.stat()
    _need(stat.S_ISREG(st.st_mode), f'not a regular input: {path.name}')
    return [st.st_dev, st.st_ino, st.st_uid, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _identity(path, *, header_bytes=None):
    before = _stat(path)
    _need(header_bytes is None or (type(header_bytes) is int and 0 < header_bytes <= before[3]), 'invalid header extent')
    sha = _digest(path, header_bytes)
    _need(_stat(path) == before, f'input changed while reading: {path.name}')
    return dict(realpath=str(path.resolve(strict=True)), stamp=before, sha256=sha, header_bytes=header_bytes)


def _json(data):
    def pairs(items):
        value = dict(items)
        _need(len(items) == len(value), 'duplicate receipt field')
        return value

    def constant(_):
        raise ValueError('cuda-down: non-finite JSON constant')

    return json.loads(data, object_pairs_hook=pairs, parse_constant=constant)


def _exact(actual, wanted):
    # Python equality allows bool/int and integer/float aliases, which are not valid protocol receipts.
    return json.dumps(actual, sort_keys=True) == json.dumps(wanted, sort_keys=True)


def _positive(value):
    return type(value) in (int, float) and 0 < value <= 1e100 and math.isfinite(value)


def _symbols(symbols):
    _need(isinstance(symbols, dict) and symbols.keys() == KERNELS.keys(), 'unbound down symbols')
    for key, name in symbols.items():
        _need(isinstance(name, str) and re.fullmatch(r'_Z[A-Za-z0-9_]{1,253}', name) and KERNELS[key] in name,
              'unexpected down symbol')
    return symbols


def layout_evidence(text, gguf, file_bytes):
    """Check every split tensor offset against the read-only GGUF header, not against other pack rows."""
    lines = text.splitlines()
    _need(len(lines) == LAYERS + 1 and lines[0].startswith('# strata native experts v3:') and
          f'(n_expert {EXPERTS}, total {LAYERS * EXPERTS * BLOB_BYTES};' in lines[0], 'native layout header')
    _need(_exact(gguf['model_counts'], [LAYERS, EXPERTS, 8]) and type(gguf['data_start']) is int and
          0 < gguf['data_start'] < file_bytes, 'native GGUF geometry')
    tensors = gguf['tensors']
    _need(isinstance(tensors, dict) and len(tensors) == 3 * LAYERS, 'incomplete native tensors')
    ranges = []
    for i, line in enumerate(lines[1:]):
        _need(re.fullmatch(r'[0-9]+(?: [0-9]+){7}', line), 'unexpected native layout row or shard')
        layer, gu, down, offset, blob, *absolute = map(int, line.split())
        _need((layer, gu, down, offset, blob) == (i, 23, 12, i * EXPERTS * BLOB_BYTES, BLOB_BYTES),
              'native layout is not 23/12 with contiguous packed blob indices')
        for role, start in zip(TENSOR_NAMES, absolute):
            name = f'blk.{i}.ffn_{role}_exps.weight'
            is_down = role == 'down'
            length = EXPERTS * (DOWN_BYTES if is_down else GU_BYTES)
            shape = [512, 2048, EXPERTS] if is_down else [2048, 512, EXPERTS]
            _need(_exact(tensors.get(name), [12 if is_down else 23, shape, start, length]),
                  f'GGUF type, shape, byte size or offset: {name}')
            _need(gguf['data_start'] <= start <= file_bytes - length and start % 32 == 0, 'tensor range outside GGUF')
            ranges.append((start, start + length))
    ranges.sort()
    _need(all(prev[1] <= curr[0] for prev, curr in zip(ranges, ranges[1:])), 'overlapping tensor ranges')
    return dict(layers=LAYERS, experts=EXPERTS, active_experts=8, geometry=list(GEOMETRY),
                bytes_per_expert=BLOB_BYTES, down_bytes=DOWN_BYTES, proven_tensor_ranges=len(ranges))


def resource_evidence(lines):
    """Read cuobjdump -res records scoped to the actual emitted SM86 symbol names."""
    scope = False
    current = None
    resources = {}
    for line in lines:
        if arch := re.fullmatch(r'\s*arch\s*=\s*(\w+)\s*', line):
            scope = arch[1] == 'sm_86'
            current = None
        elif match := re.fullmatch(r'\s*Function\s+(\S+):\s*', line):
            current = next((role for role, fragment in KERNELS.items() if scope and fragment in match[1]), None)
            if current:
                _need(current not in resources, 'duplicate SM86 resource symbol')
                resources[current] = dict(symbol=match[1])
        elif current and (values := re.findall(r'([A-Z]+(?:\[\d+\])?):\s*(\d+)', line)):
            row = resources[current]
            for field, raw in values:
                _need(field not in row, 'duplicate resource counter')
                row[field] = int(raw)
    _symbols({role: row['symbol'] for role, row in resources.items()})
    for row in resources.values():
        _need({'REG', 'STACK', 'SHARED', 'LOCAL'} <= row.keys() and row['REG'] > 0, 'incomplete CUDA resources')
    return resources


_SECTION = re.compile(r'^\s*\.section\s+(\S+?)[,\s]')
_SITE = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s*(?:@!?[A-Z]+\d*\s+)?([A-Z][A-Z0-9.]*)\b.*;')


def sass_evidence(lines, symbols):
    """Read actual nvdisasm .text sections, reporting static sites, not executed instruction counts."""
    by_section = {'.text.' + name: role for role, name in _symbols(symbols).items()}
    active = None
    sections = {}
    for line in lines:
        if match := _SECTION.match(line):
            active = by_section.get(match[1])
            if active:
                _need(active not in sections, 'duplicate down SASS section')
                sections[active] = dict(global_loads=[], shared_loads=[], local_loads=[], local_stores=[], dp4a=[], branches=[])
                last_offset = -1
        elif active and (match := _SITE.match(line)):
            op, offset = match[2], int(match[1], 16)
            _need(offset > last_offset, 'duplicate or misordered SASS instruction address')
            last_offset = offset
            op_base = op.split('.')[0]
            bucket = {'LDG': 'global_loads', 'LDS': 'shared_loads', 'LDL': 'local_loads',
                      'STL': 'local_stores', 'BRA': 'branches', 'BRX': 'branches', 'JMP': 'branches',
                      'JMX': 'branches'}.get(op_base)
            if op.startswith('IDP.4A'):
                bucket = 'dp4a'
            if bucket:
                sections[active][bucket].append([offset, op])
    _need(sections.keys() == symbols.keys() and all(r['global_loads'] and r['dp4a'] and r['branches']
                                                   for r in sections.values()), 'missing SM86 SASS or expected sites')
    return sections


def _emit_sections(src, dest, match_section, symbols):
    """Keep only the relevant bodies from a private disassembly or emitted PTX dump."""
    active = False
    with src.open() as lines, dest.open('x') as out:
        for line in lines:
            name = match_section(line)
            if name is not None:
                active = name in symbols.values()
            if active:
                out.write(line)


def _section(line):
    match = _SECTION.match(line)
    return match[1].removeprefix('.text.') if match else None


_PTX_ENTRY = re.compile(r'^\s*(?:(?:\.visible|\.weak)\s+)?\.entry\s+([A-Za-z0-9_]+)\s*\(')


def _ptx_evidence(src, dest, symbols):
    seen = {}
    role_by_name = {name: role for role, name in symbols.items()}
    with src.open() as lines, dest.open('x') as out:
        active = None
        scope = False
        for line in lines:
            code = line.partition('//')[0]
            if target := re.match(r'^\s*\.target\s+(\w+)', code):
                scope = target[1] == 'sm_86'
            if entry := _PTX_ENTRY.match(code):
                _need(active is None, 'incomplete emitted down PTX body')
                active = role_by_name.get(entry[1]) if scope else None
                if active:
                    _need(active not in seen, 'duplicate emitted down PTX')
                    seen[active] = depth = 0
                    started = False
            if active:
                out.write(line)
                opened = code.count('{')
                started |= opened > 0
                depth += opened - code.count('}')
                _need(depth >= 0, 'unbalanced emitted down PTX body')
                if re.search(r'\bdp4a\.', code):
                    seen[active] += 1
                if started and depth == 0:
                    active = None
    _need(active is None and seen.keys() == symbols.keys() and all(seen.values()),
          'pinned fatbinary lacks the expected emitted PTX')
    return dict(origin='emitted', static_dp4a_sites=seen)


def _frame_size(entries):
    return 2 * PAD + (entries + entries // 4 + 4) * ROW_BYTES


PHASE0_FRAME_BYTES = sum(map(_frame_size, PHASE0_COUNTS))


def _base_header(phase):
    return dict(protocol=1, phase=phase, sm=86, seed=SEED, geometry=list(GEOMETRY))


def _full_frame(data, symbol, split):
    _need(isinstance(data, bytes), 'full-phase stdout must be bytes')
    boundary = data.find(b'\n', 0, PHASE0_HEADER_MAX_BYTES)
    _need(boundary > 0 and len(data) - boundary - 1 == PHASE0_FRAME_BYTES, 'short or extra full-phase frame')
    header = _json(data[:boundary])
    _need(isinstance(header, dict), 'invalid full-phase header')
    launches = header.get('launches')
    _need(isinstance(launches, list) and len(launches) == 2 and all(type(n) is int and 2 <= n <= 8 for n in launches),
          'not full grouped expert dispatch')
    supporting = header.get('supporting')
    _need(isinstance(supporting, list) and len(supporting) == len(launches) and
          all(isinstance(row, list) and len(row) == n - 1 and
              all(isinstance(name, str) and re.fullmatch(r'_Z[A-Za-z0-9_]{1,253}', name) and
                  not any(k in name for k in ('down_kernel', 'down_multi_kernel')) for name in row) and
              row == sorted(row) for n, row in zip(launches, supporting)), 'invalid full-phase supporting launches')
    _need(_exact(header, dict(_base_header(0), split=split, down=symbol, launches=launches, supporting=supporting)),
          'full-phase dispatch drift')
    return memoryview(data)[boundary + 1:], launches, supporting


def phase0_evidence(control, treatment, *, symbols):
    """Accept only exact byte parity, active finite rows and intact holes, in separate process receipts."""
    symbols = _symbols(symbols)
    a, n_a, gu_a = _full_frame(control, symbols['old'], 0)
    b, n_b, gu_b = _full_frame(treatment, symbols['multi'], 1)
    _need(n_a == n_b and gu_a == gu_b, 'full-phase supporting dispatch drift')
    _need(a == b, 'full-phase output drift')
    base = 0
    poison = b'\xff' * ROW_BYTES
    for n in PHASE0_COUNTS:
        cap = n + n // 4 + 4
        end = base + _frame_size(n)
        _need(a[base:base + PAD] == poison[:PAD] and a[end - PAD:end] == poison[:PAD], 'full-phase output guard')
        active = {1 + i + i // 4 for i in range(n)}
        for i in range(cap):
            pos = base + PAD + i * ROW_BYTES
            row = a[pos:pos + ROW_BYTES]
            if i in active:
                signal = False
                for (value,) in struct.iter_unpack('<f', row):
                    _need(math.isfinite(value), 'full-phase non-finite output')
                    signal |= value != 0
                _need(signal, 'full-phase active destination has no signal')
            else:
                _need(row == poison, 'full-phase inactive destination overwritten')
        base = end
    return dict(passed=True, counts=list(COUNTS), empty=True, bytes=len(a), output_sha256=hashlib.sha256(a).hexdigest(),
                launch_counts=n_a, supporting_symbols=gu_a, symbols=symbols.copy())


def _ratios(samples):
    a, b, c = map(median, zip(*samples))
    faster, slower = sorted((a, c))
    return (a, b, c), faster / b, slower / faster


def _paired_interval(rows):
    rng = random.Random(SEED)
    draws = sorted(_ratios(rng.choices(rows, k=len(rows)))[1] for _ in range(10_000))
    return [draws[250], draws[9750]]


def phase2_evidence(data, *, symbols):
    """Require the entire fixed A1/B/A2 schedule, then screen against both flanks and drift."""
    symbols = _symbols(symbols)
    _need(isinstance(data, bytes) and len(data) <= PHASE2_MAX_BYTES and data.endswith(b'\n'), 'bad phase-2 frame')
    rows = data.splitlines()
    _need(len(rows) == 1 + len(WIDTHS) * TRIPLETS, 'incomplete phase-2 triplets')
    header = dict(_base_header(2), **symbols, counts=list(COUNTS), empty=True, bitwise=True, scratch=True,
                  sentinels=True, warmups=WARMUPS, launches=LAUNCHES)
    _need(_exact(_json(rows[0]), header), 'phase-2 parity or dispatch missing')
    results = {}
    elapsed = 0.0
    for width in WIDTHS:
        samples = []
        for j in range(TRIPLETS):
            row = _json(rows[1 + width * TRIPLETS + j])
            triple = row.get('ms') if isinstance(row, dict) else None
            _need(isinstance(triple, list) and len(triple) == 3 and all(_positive(x) and 1e-6 <= x <= 30_000 for x in triple)
                  and _exact(row, dict(width=width, triplet=j, ms=triple)), 'bad or misordered phase-2 timing triplet')
            samples.append(triple)
            elapsed += sum(triple)
        (a, b, c), ratio, drift = _ratios(samples)
        faster = min(a, c)
        results['mix' if width == 0 else f't{width}'] = dict(
            median_us_per_launch=[x * 1000 / LAUNCHES for x in (a, b, c)], ratio=ratio, flank_drift=drift,
            paired_wins=sum(y < min(x, z) for x, y, z in samples), triplets=TRIPLETS,
            nonregressing=b <= 1.03 * faster,
        )
        if width == 0:
            primary = results['mix']
            primary['at_least_5pct_lower_time'] = b <= 0.95 * faster
            primary['paired_ci95'] = _paired_interval(samples)
    _need(elapsed <= 30_000, 'events exceed the transient unit time bound')
    reasons = []
    if not primary['at_least_5pct_lower_time']:
        reasons.append('mix-gain-below-5pct-time')
    if primary['ratio'] <= primary['flank_drift']:
        reasons.append('mix-gain-not-above-flank-drift')
    if primary['paired_ci95'][0] <= 1:
        reasons.append('mix-paired-lower-bound-not-above-one')
    reasons.extend(f'{name}-regression' for name, result in results.items()
                   if name != 'mix' and not result['nonregressing'])
    return dict(passed=not reasons, reasons=reasons, results=results, total_timing_seconds=elapsed / 1000,
                bitwise=True, sentinels=True, scratch_unchanged=True, symbols=symbols.copy(),
                launch_counts=dict(warmups=WARMUPS, measured=LAUNCHES))


def decide(phase2, phase0_control, phase0_split, *, symbols):
    down = phase2_evidence(phase2, symbols=symbols)
    full = phase0_evidence(phase0_control, phase0_split, symbols=symbols)
    return dict(advance_to_serving_screen=down['passed'] and full['passed'], phase2=down, phase0=full,
                serving_switch=dict(FORMAT_SWITCH), workload=workload_evidence())


def workload_evidence():
    """Logical decode passes over Q4_K weights, not measured memory traffic."""
    groups = [2, 3, 4]
    return dict(input='seeded-synthetic', groups=groups, grid_groups=len(groups) + 2, group_chunk=4,
                bytes_per_expert=BLOB_BYTES, down_bytes=DOWN_BYTES,
                logical_weight_pass_bytes=dict(per_entry=sum(groups) * DOWN_BYTES,
                                               grouped=sum((n + 3) // 4 for n in groups) * DOWN_BYTES))


def ceiling_evidence(geometry, verified_probe, hit_fraction, *, baseline_stage_fraction=None, stage_ratio=None):
    """Use owner-attested, matched bandwidth/compute measurements; no invented stage fraction."""
    from deep256_bounds import bounds

    metrics = ('h2d', 'd2h', 'd2d_read_write', 'host_read_write', 'bf16')
    _need(all(_positive(verified_probe[k]['median']) and verified_probe[k]['unit'] ==
              ('TFLOP/s' if k == 'bf16' else 'GB/s') for k in metrics), 'unusable verified ceiling probe')
    _need(baseline_stage_fraction is None or (type(baseline_stage_fraction) in (float, int)
                                             and 0 <= baseline_stage_fraction <= 1), 'invalid baseline stage fraction')
    _need(stage_ratio is None or _positive(stage_ratio), 'invalid matching stage ratio')
    ceiling = None
    if baseline_stage_fraction is not None and stage_ratio is not None:
        f = baseline_stage_fraction
        ceiling = 1 / (1 - f + f / stage_ratio)
    return dict(ceilings={k: verified_probe[k]['median'] for k in metrics},
                envelope=bounds(geometry, verified_probe, hit_fraction), stage_fraction=baseline_stage_fraction,
                estimated_stage_only_speedup=ceiling, workload=workload_evidence())


def ceiling_geometry(terminal, stock_cfg):
    from deep256_bounds import geometry

    return geometry(terminal, stock_cfg)


# Execute the pinned installed reader inside the offline isolation prefix. Only headers are read.
_GGUF = '''
import json, re, runpy, sys
from pathlib import Path
gg = runpy.run_path(sys.argv[1])['GGUFFile'](Path(sys.argv[2]))
rows = [t for t in gg.tensors if re.fullmatch(r'blk\\.\\d+\\.ffn_(?:gate|up|down)_exps\\.weight', t.name)]
if len({t.name for t in rows}) != len(rows):
    raise ValueError('duplicate native tensors')
print(json.dumps(dict(data_start=gg.data_start, model_counts=[gg.metadata['qwen4exp.' + n] for n in
    ('block_count', 'expert_count', 'expert_used_count')], tensors={t.name: [t.type_id, t.shape,
    gg.data_start + t.offset, t.expected_bytes()] for t in rows})))
'''


def _tool(name):
    found = shutil.which(name)
    _need(found is not None and Path(found).is_absolute(), f'missing {name}')
    return Path(found).resolve(strict=True)


def _compile_record(records, sm, source):
    rows = [r for r in records if r['file'] == str(source)]
    _need(len(rows) == 1 and Path(rows[0]['directory']) == sm, f'unbound compile recipe for {source.name}')
    row = rows[0]
    args = shlex.split(row['command'])
    target = row['output']
    tail = args[-4:]
    _need(not Path(target).is_absolute() and '..' not in Path(target).parts and
          (tail == ['-o', target, '-c', str(source)] or (source.suffix == '.cu' and
           tail == ['-c', str(source), '-o', target])), 'unexpected compile command')
    return args, target


def _link_command(raw, target, tool):
    lines = raw.decode().splitlines()
    _need(bool(lines), 'missing installed link recipe')
    args = shlex.split(lines[-1])
    _need(args[:2] == [':', '&&'] and args[-2:] == ['&&', ':'], 'unexpected link recipe shell')
    args = args[2:-2]
    _need(args[0] == tool and args.count('-o') == 1 and args[args.index('-o') + 1] == target and
          args.count('libstrata_kernels.a') == 1, 'unexpected stock link inputs')
    return args


def _output_arg(args, path):
    args[args.index('-o') + 1] = str(path)


def _host_symbols(data):
    present = set()
    for line in data.decode().splitlines():
        if match := re.match(r'^[0-9a-fA-F]+\s+T\s+strata::kernels::(\w+)\(', line):
            present.add(match[1])
    required = {'native_expert_grouped', 'native_expert_set_mode', 'iq_set_old_kernels',
                'native_expert_layout', 'native_expert_supported', 'native_expert_scratch_bytes', 'quantize_q8_1_rows'}
    _need(required <= present, 'required native host symbols not linked')
    return sorted(required)


def device_spec(stage, runtime_lib, args, limit, *, split=False):
    env = dict(PATH='/usr/bin:/bin', HOME=str(stage), TMPDIR=str(stage), LC_ALL='C',
               LD_LIBRARY_PATH=str(runtime_lib), CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_DISABLE_PTX_JIT='1')
    if split:
        env['STRATA_KQ_SPLIT'] = '1'
    return dict(argv=['/usr/bin/env', '-i', *(f'{k}={v}' for k, v in env.items()), *args],
                probe_argv=args, env=env, cwd=str(stage), stdout_max_bytes=limit)


def _probe_specs(stage, binary, runtime_lib, symbols):
    probes = {}
    for name, mode, split in (('phase2', '--phase2', True), ('phase0_control', '--phase0', False),
                              ('phase0_split', '--phase0', True)):
        args = [str(binary), mode, symbols['old'], symbols['multi']]
        limit = PHASE2_MAX_BYTES if name == 'phase2' else PHASE0_HEADER_MAX_BYTES + PHASE0_FRAME_BYTES
        probes[name] = device_spec(stage, runtime_lib, args, limit, split=split)
    return probes


def verify_build(manifest):
    """Offline pre-lease re-attestation; do not hash all archives inside the timed interval."""
    for path, frozen in manifest['inputs'].items():
        _need(_identity(Path(path), header_bytes=frozen['header_bytes']) == frozen, f'frozen input changed: {Path(path).name}')
    for path, frozen in manifest['outputs'].items():
        _need(_identity(Path(path)) == frozen, f'build evidence changed: {Path(path).name}')


def _seal_build(stage, manifest):
    verify_build(manifest)
    path = stage / 'build.json'
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o400), 'w') as f:
        json.dump(manifest, f, sort_keys=True, indent=2)
        f.write('\n')
    return manifest


def build(run, *, arithmetic=None):
    """Use one pinned, device-hidden toolchain for both native probes."""
    data = Path(os.environ['INFER_DATA_DIR'])
    run = Path(run)
    _need(data.is_absolute() and data.resolve(strict=True) == data and data.is_dir(), 'canonical data root required')
    root = data / 'qwen4-trial'
    _need(run.parent == root / 'optimization' and re.fullmatch(r'public-[1-9][0-9]*-[A-Za-z0-9]{8}', run.name) and
          run == run.resolve(strict=True) and run.is_dir() and os.getuid() != 0 and run.stat().st_uid == os.getuid() and
          stat.S_IMODE(run.stat().st_mode) == 0o700, 'private public-issue directory required')
    _need(shutil.disk_usage(run).free >= (16 << 30) + (350 << 20), 'disk reserve')
    track = 'cuda-down' if arithmetic is None else 'expert-arithmetic'
    source = PROBE if arithmetic is None else DRIVER.with_name('deep256_expert_arithmetic.cpp')
    stage = run / track
    stage.mkdir(mode=0o700)
    install = root / 'strata'
    engine = install / 'repo/engine'
    sm = install / 'build/sm86'
    helpfix = sm.parent / 'helpfix'
    native = data / 'models/Qwen4-35B-A3B-UD-IQ4_XS/strata-q4_lite'
    gguf = native / 'trunk40.gguf'
    records_file = sm / 'compile_commands.json'
    ninja = sm.parent / 'tools/bin/ninja'
    reader = install / 'repo/terminal/tools/gguf_reader.py'
    native_layout = native / 'pack-trunk40/native_experts.txt'
    kernel_obj = sm / 'CMakeFiles/strata_kernels.dir/src/kernels/cuda/iq_kernels.cu.o'
    archive = sm / 'libstrata_kernels.a'
    pin_paths = dict(engine_source=engine / CUDA_SOURCE, engine_object=kernel_obj, engine_archive=archive,
                     helpfix=helpfix / 'strata', helpfix_script=helpfix / 'relink.sh', helpfix_object=helpfix / 'generate.o',
                     compile_db=records_file, build_recipe=sm / 'build.ninja', ninja=ninja, native_layout=native_layout,
                     gguf_reader=reader)
    inputs = {}

    def record(path, *, header_bytes=None):
        if str(path) not in inputs:
            inputs[str(path)] = _identity(path, header_bytes=header_bytes)
        return inputs[str(path)]['sha256']

    for name, path in pin_paths.items():
        _need(record(path) == PINS[name], f'unsupported installed {name}')
    records = _json(records_file.read_bytes())
    nvcc, item = _compile_record(records, sm, engine / CUDA_SOURCE)
    _need(sm / item == kernel_obj and '--generate-code=arch=compute_86,code=[compute_86,sm_86]' in nvcc and
          '-ccbin=/usr/bin/g++' in nvcc, 'installed kernel is not pinned SM86 CUDA')
    toolkit = Path(nvcc[0]).parent.parent
    runtime_lib = toolkit / 'lib64'
    cc, object_path = _compile_record(records, sm, engine / FIXTURE_SOURCE)
    _, generate = _compile_record(records, sm, engine / GENERATE_SOURCE)
    _need(cc[0] == '/usr/bin/g++', 'unexpected installed C++ compiler')
    cuobjdump, nvdisasm = (_tool(n) for n in ('cuobjdump', 'nvdisasm'))
    ar, nm, nice, ionice, bwrap = (_tool(n) for n in ('ar', 'nm', 'nice', 'ionice', 'bwrap'))
    python = Path('/usr/bin/python3')
    for path in (DRIVER, source, Path(cc[0]), python, cuobjdump, nvdisasm, ar, nm, nice, ionice, bwrap,
                 Path('/usr/bin/env'), Path(nvcc[0]), toolkit / 'bin/ptxas', runtime_lib / 'libcudadevrt.a',
                 runtime_lib / 'libcudart.so.12', sm.parent / 'nvcc12-gcc15-compat.hpp'):
        record(path)
    prefix = [str(nice), '-n', '19', str(ionice), '-c', '3', str(bwrap), '--die-with-parent', '--unshare-net',
              '--unshare-pid', '--ro-bind', '/', '/', '--dev', '/dev', '--tmpfs', '/sys', '--proc', '/proc',
              '--bind', str(stage), str(stage)]
    env = dict(PATH='/usr/bin:/bin', HOME=str(stage), TMPDIR=str(stage), LC_ALL='C', CCACHE_DISABLE='1',
               CUDA_VISIBLE_DEVICES='', LD_LIBRARY_PATH=str(runtime_lib), PYTHONDONTWRITEBYTECODE='1')
    commands = []

    def call(args, *, cwd=sm, output=None):
        argv = [*prefix, *map(str, args)]
        commands.append(dict(argv=argv, cwd=str(cwd), stdout=str(output) if output else None))
        kwargs = dict(env=env, cwd=cwd, stdin=subprocess.DEVNULL, check=True, timeout=120)
        with (stage / 'build.stderr').open('ab') as log:
            if output is None:
                return subprocess.run(argv, stdout=subprocess.PIPE, stderr=log, **kwargs).stdout
            with output.open('xb') as f:
                subprocess.run(argv, stdout=f, stderr=log, **kwargs)

    initial_gguf = _stat(gguf)
    gg = _json(call([python, '-I', '-B', '-c', _GGUF, reader, gguf]))
    model = layout_evidence(native_layout.read_text(), gg, initial_gguf[3])
    record(gguf, header_bytes=gg['data_start'])
    _need(_stat(gguf) == initial_gguf, 'native asset changed during geometry binding')
    member = stage / kernel_obj.name
    _need(call([ar, 't', archive]).splitlines().count(kernel_obj.name.encode()) == 1, 'archive member missing or duplicated')
    call([ar, 'p', archive, kernel_obj.name], output=member)
    _need(_digest(member) == PINS['engine_object'], 'archive member does not match pinned object')
    member.unlink()
    kernel_exports = _host_symbols(call([nm, '--defined-only', '-C', kernel_obj]))

    def link_recipe(target):
        args = _link_command(call([ninja, '-C', sm, '-t', 'commands', target]), target, cc[0])
        for filename in dict.fromkeys(arg for arg in args if arg not in (generate, object_path)):
            if filename.endswith(('.o', '.a', '.so')):
                record(sm / filename)
        return args

    stock = link_recipe('strata')
    _need(stock.count(generate) == 1, 'helpfix translation unit not in link')
    stock[stock.index(generate)] = str(helpfix / 'generate.o')
    baseline = stage / 'helpfix-relinked'
    _output_arg(stock, baseline)
    call(stock)
    _need(_digest(baseline) == PINS['helpfix'], 'cannot reproduce installed helpfix link')
    baseline.unlink()

    probe_obj = stage / 'probe.o'
    depfile = stage / 'probe.d'
    flags = ['-std=c++20', '-fno-fast-math'] if arithmetic is not None else []
    call([*cc[:-4], *flags, '-MD', '-MF', depfile, '-o', probe_obj, '-c', source])
    target, delim, graph = depfile.read_text().replace('\\\n', '').partition(':')
    _need(delim and target == str(probe_obj) and graph.strip(), 'invalid C++ dependency recipe')
    for name in shlex.split(graph):
        record(sm / name)
    depfile.unlink()
    for program in ('cc1plus', 'as', 'ld', 'collect2'):
        path = call([cc[0], f'-print-prog-name={program}']).decode().strip()
        record(Path(path) if Path(path).is_absolute() else Path('/usr/bin') / path)
    version = call([cc[0], '-dumpfullversion']).decode().strip()
    probe_link = link_recipe('iq_multi_parity')
    _need(probe_link.count(object_path) == 1, 'cannot bind installed probe link recipe')
    probe_link[probe_link.index(object_path)] = str(probe_obj)
    if arithmetic is not None:
        cpu, quant = 'libstrata_kernels_cpu.a', 'libstrata_quant.a'
        _need(stock.count(cpu) == 1 and probe_link.count(quant) == 1 and cpu not in probe_link and
              record(sm/cpu) == '201afa646b8e36857dfefa0e44aea41ffb47f49f19914ffcd11a19c793aa7f33' and
              record(sm/quant) == 'c064ebbe2129c119ec8e508d48c7f68ccdf71ce1f9c710cc9da1f0957c73577b',
              'unbound native CPU archives')
        probe_link.insert(probe_link.index(quant), cpu)
        probe_link.append('-pthread')
    binary = stage / (track + '-probe')
    _output_arg(probe_link, binary)
    call(probe_link)
    _need(_host_symbols(call([nm, '--defined-only', '-C', binary])) == kernel_exports, 'probe symbols changed')
    probe_obj.unlink()
    binary.chmod(0o500)
    common = dict(protocol=1, track=track, engine_sha256=PINS['helpfix'], inputs=inputs, build_env=env,
                  commands=commands, compiler_version=version, installed_cuda_compile=nvcc,
                  archive_member_sha256=PINS['engine_object'], exports=kernel_exports, model_layout=model,
                  unit_properties=dict(UNIT_PROPERTIES), host_floors=dict(HOST_FLOORS))
    if arithmetic is not None:
        args = [str(binary), str(gguf), *map(str, arithmetic['offsets'])]
        control = call([binary, '--cpu-control', *args[1:]], cwd=stage)
        _need(control == b'cpu-control: 32 repeat pairs\n', 'incomplete CPU control')
        (stage/'build.stderr').chmod(0o400)
        return _seal_build(stage, dict(common, outputs={str(binary): _identity(binary)},
                                       selection=arithmetic, cpu_control=control.decode().strip()))

    # Disassemble the actual installed object, not source-compiled approximations or another GPU architecture.
    res = call([cuobjdump, '--dump-resource-usage', '-arch', 'sm_86', kernel_obj]).decode()
    resources = resource_evidence(res.splitlines())
    symbols = {role: row['symbol'] for role, row in resources.items()}
    call([cuobjdump, '-xelf', 'all', kernel_obj], cwd=stage)
    cubins = list(stage.glob('*.cubin'))
    _need(len(cubins) == 1 and cubins[0].name.endswith('.sm_86.cubin'), 'missing or ambiguous SM86 cubin')
    cubin = cubins[0]
    cubin_sha256 = _digest(cubin)
    full_sass = stage / 'cubin.sass'
    call([nvdisasm, '-c', '-ndf', cubin], output=full_sass)
    with full_sass.open() as lines:
        sass = sass_evidence(lines, symbols)
    down_sass = stage / 'down.sass'
    _emit_sections(full_sass, down_sass, _section, symbols)
    full_sass.unlink()
    cubin.unlink()
    full_ptx = stage / 'object.ptx'
    call([cuobjdump, '-ptx', '-arch', 'sm_86', kernel_obj], output=full_ptx)
    down_ptx = stage / 'down.ptx'
    ptx = _ptx_evidence(full_ptx, down_ptx, symbols)
    full_ptx.unlink()
    for artifact in (down_sass, down_ptx, stage / 'build.stderr'):
        artifact.chmod(0o400)
    return _seal_build(stage, dict(common, outputs={str(p): _identity(p) for p in (binary, down_sass, down_ptx)},
                                   cubin_sha256=cubin_sha256, symbols=symbols, resources=resources, sass=sass,
                                   ptx=ptx, switch=dict(FORMAT_SWITCH), workload=workload_evidence(),
                                   probes=_probe_specs(stage, binary, runtime_lib, symbols),
                                   probe_order=['phase0_control', 'phase0_split', 'phase2'],
                                   package_seconds=dict(unit_runtime_reserve=90, unit_stop_wait_reserve=15)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    build(args.run)
    print('Offline CUDA build sealed in cuda-down/build.json')


if __name__ == '__main__':
    main()
