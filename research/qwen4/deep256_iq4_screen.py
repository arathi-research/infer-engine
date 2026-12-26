#!/usr/bin/env python3
"""Offline IQ4_XS A/B/A screen. The default builds and checks parity without timing."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from deep256_rows_build import ROOT, pin, require

HERE = Path(__file__).resolve().parent
ENGINE = ROOT / 'strata/repo/engine'
MODEL = ROOT.parent / 'models/Qwen4-35B-A3B-UD-IQ4_XS/strata-q4_lite'
CPU = 14  # i7-14700 P-core, SMT sibling 15
SOURCES = {
    'src/kernels/cpu/iq_avx2.cpp': 'd4eac96e8152cc857f6b6374ef199ffffd0eb68390aff324f21d288a1451fea8',
    'src/kernels/cpu/iq_avx2_rows.inl': 'aa26e91cb2c630305e5b429d0b3bbbaf2c7ec5dd17635ab3e892b2d16beeb591',
    'include/strata/quant/strata-quant-common.h': '4fdfec7553436c5c9e439540b523301c197cc480b23743529a0760c9fd7e95af',
}


def gate():
    layout = (MODEL/'pack-trunk40/native_experts.txt').read_bytes()
    pin(layout, 'ea65c16d11160ec76664f2140147219eb1bbd99dfe350818f7c8d9c7a75e9713')
    offset = int(layout.splitlines()[1].split()[5])
    with (MODEL/'trunk40.gguf').open('rb') as model:
        model.seek(offset)
        weights = model.read(512 * 8 * 136)
    pin(weights, '3dc20eaa5ac516d13453ab5395d889d112bbf20ce5bc4c82c3cfa047117f5059')
    return weights


def summarize(lines):
    samples = {(isa, nt): [] for isa in (0, 1) for nt in (1, 4)}
    for line in lines:
        isa, nt, a1, b, a2 = line.split()
        triple = list(map(float, (a1, b, a2)))
        require(all(math.isfinite(x) and x > 0 for x in triple), 'invalid arm time')
        samples[int(isa), int(nt)].append(triple)
    results = {}
    for (isa, nt), rows in samples.items():
        require(len(rows) == 17, 'incomplete timing bracket')
        a1, b, a2 = map(median, zip(*rows))
        results[f'{"vnni" if isa else "avx2"}_t{nt}'] = dict(
            ns_per_row=[a1, b, a2], threshold_met=b <= min(a1, a2) * (0.95 if nt == 1 else 1.03),
            paired_wins=sum(y < min(x, z) for x, y, z in rows), samples=rows)
    return dict(results=results, advance=all(r['threshold_met'] for r in results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--time', action='store_true', help='time a previously verified build')
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run.resolve(strict=True)
    require(run.parent == ROOT/'optimization' and run.name.startswith('epoch57-') and
            run.stat().st_mode & 0o777 == 0o700 and run.stat().st_uid == os.getuid(), 'private run required')
    flags = set(Path('/proc/cpuinfo').read_text().split('flags', 1)[1].splitlines()[0].split())
    require({'avx2', 'avx_vnni', 'fma', 'f16c'} <= flags and CPU in os.sched_getaffinity(0), 'unsupported host')
    for name, digest in SOURCES.items():
        pin((ENGINE/name).read_bytes(), digest)
    weights = gate()
    binary = run/'avx'
    manifest = run/'avx-build.json'
    sources = [HERE/'deep256_iq4_avx.cpp', HERE/'deep256_iq4_bench.cpp']
    cmd = ['/usr/bin/g++', '-std=c++20', '-O3', '-DNDEBUG', '-mavx2', '-mfma', '-mf16c',
           '-DSTRATA_AVXVNNI=1', '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections',
           *(f'-I{ENGINE/path}' for path in ('include', 'third_party/ggml', 'src/kernels/cpu')),
           '-o', str(binary), *map(str, sources)]
    if not args.time:
        require(not binary.exists() and not manifest.exists(), 'new build directory required')
        subprocess.run(cmd, check=True)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [*sources, Path(__file__), binary]}
    build = dict(command=cmd, sha256=hashes, stock=SOURCES, cpu=CPU,
                 compiler=subprocess.check_output([cmd[0], '-dumpfullversion'], text=True).strip())
    output = run/'avx.json'
    if args.time:
        require(json.loads(manifest.read_text()) == build and not output.exists(), 'build drift or repeated timing')
    os.environ.pop('STRATA_IQ_PREFETCH', None)
    result = subprocess.run(['taskset', '-c', str(CPU), str(binary), *(['--time'] if args.time else [])],
                            input=weights, stdout=subprocess.PIPE, check=True)
    if not args.time:
        manifest.write_text(json.dumps(build, indent=2) + '\n')
        print('Bit parity: synthetic and native gate, T1/T4, AVX2 and AVX-VNNI')
        return
    report = summarize(result.stdout.decode().splitlines())
    output.write_text(json.dumps(report, indent=2) + '\n')
    for name, row in report['results'].items():
        print(name, row['ns_per_row'], 'wins', row['paired_wins'])
    print('Advance CPU candidate:', report['advance'])


if __name__ == '__main__':
    main()
