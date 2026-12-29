"""Private signed IQ4_XS product probe; no endpoint access or timing."""
import hashlib
from pathlib import Path
import re

import deep256_campaign_down as down
from deep256_native_build import Build
from deep256_panel import _json, need

HERE = Path(__file__).resolve().parent
PROBE = HERE/'deep256_signed_vnni.cpp'
STOCK_SHA256 = '770220492a2476af0c8cdd8e738f55c83dc9c30b18b0506278f13553c406f30b'


def assess(row, assembly):
    """Validate complete aggregate probe output and symbol-specific VEX evidence."""
    fixed = {'seed': 173, 'legal_blocks': 768, 'extreme_blocks': 256,
             'legal_groups': 6088, 'extreme_groups': 2048,
             'pair_bound': 32512, 'lane_bound': 16646144}
    stock_counts = {'stock_legal_mismatches': 6088, 'stock_extreme_mismatches': 2048,
                    'unexplained_stock_mismatches': 8136, 'stock_reduction_mismatches': 1024}
    candidate_counts = {'candidate_legal_mismatches': 6088, 'candidate_extreme_mismatches': 2048,
                        'candidate_reduction_mismatches': 1024}
    need(isinstance(row, dict) and set(row) == set(fixed) | set(stock_counts) | set(candidate_counts)
         | {'avx2', 'vnni', 'guard_failures'}, 'invalid probe fields')
    need(all(type(row[k]) is int and row[k] == v for k, v in fixed.items()), 'invalid probe coverage')
    need(type(row['avx2']) is bool and type(row['vnni']) is bool and
         (not row['vnni'] or row['avx2']), 'invalid instruction availability')
    for enabled, counts in ((row['avx2'], stock_counts), (row['vnni'], candidate_counts)):
        need(all((type(row[k]) is int and 0 <= row[k] <= limit) if enabled else row[k] is None
                 for k, limit in counts.items()), 'invalid path counts')
    need(type(row['guard_failures']) is int and 0 <= row['guard_failures'] <= 130176,
         'invalid guard count')
    need(isinstance(assembly, str), 'invalid disassembly')
    match = re.search(r'(?m)^[0-9a-f]+ <signed_vnni_group>:\s*\n(.*?)(?=\n[0-9a-f]+ <|\Z)', assembly, re.S)
    code = match.group(1) if match else ''
    vex = bool(re.search(r'(?im)^\s*[0-9a-f]+:\s+c[45]\s+(?:[0-9a-f]{2}\s+)+'
                         r'(?:\{vex\}\s+)?vpdpwssd\s+ymm', code))
    screen = bool(row['avx2'] and row['vnni'] and vex and not row['guard_failures'] and
                  all(row[k] == 0 for k in (*stock_counts, *candidate_counts)))
    return {**row, 'vex_ymm_vpdpwssd': vex, 'screen': screen,
            'native_stock_executed': False, 'promotion_qualified': False}


def study(source: Path) -> dict:
    source = Path(source)
    need(source.is_dir() and not source.is_symlink() and re.fullmatch(r'public-110-[A-Za-z0-9]{8}', source.name) is not None and not any(source.iterdir()), 'expected empty private run folder')
    owner = Build(source, 'signed-vnni', 110)
    stock = owner.engine/'src/quant/x86/dot_avx2.cpp'
    need(owner.bind(stock) == STOCK_SHA256, 'native signed kernel changed')
    probe_hash = owner.bind(PROBE)
    cc = owner.cc[0]
    obj = owner.stage/'probe.o'
    exe = owner.stage/'probe'
    asm = owner.stage/'probe.asm'
    dump = down._tool('objdump')
    owner.bind(dump)
    owner.call([cc, '-std=c++20', '-O2', '-ffp-contract=off', '-fno-fast-math', '-c', PROBE, '-o', obj])
    owner.call([cc, obj, '-o', exe])
    owner.call([dump, '-d', '-Mintel', obj], output=asm)
    raw = owner.call([exe], timeout=30)
    row = _json(raw)
    result = assess(row, asm.read_text())
    owner.seal([obj, exe, asm], probe_sha256=probe_hash, stock_source_sha256=STOCK_SHA256,
               probe_output_sha256=hashlib.sha256(raw).hexdigest())
    return {**result, 'probe_source_sha256': probe_hash, 'native_source_sha256': STOCK_SHA256,
            'probe_output_sha256': hashlib.sha256(raw).hexdigest(), 'build_sha256': down._digest(owner.stage/'build.json')}
