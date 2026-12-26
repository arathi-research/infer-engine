#!/usr/bin/env python3
"""Offline SM86 IQ4_XS code-byte unpack comparison. No device execution or timing."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from deep256_rows_build import CUDA, ROOT

BIN = CUDA / 'bin'
COMPAT = ROOT / 'strata/build/nvcc12-gcc15-compat.hpp'
HOST = Path('/usr/bin/g++')
SOURCE = Path(__file__).with_suffix('.cu')
HEADER = 'src/kernels/cuda/i8_expert.cuh'
HEADER_SHA = '910ffefeb564210bf9cd41a0b00836a36621161f8711cdf7d3dd7f429adf0618'
TABLE = 'include/strata/quant/strata-quant-common.h'


def stock_definition(engine):
    data = (engine / HEADER).read_bytes()
    if hashlib.sha256(data).hexdigest() != HEADER_SHA:
        raise SystemExit(f'Expected {HEADER} from 3c7556d8 ({HEADER_SHA})')
    start = data.index(b'__device__ __forceinline__ void i8_table16(')
    values = (engine / TABLE).read_bytes().split(b'GGML_TABLE_BEGIN(int8_t, kvalues_iq4nl, 16)', 1)[1]
    values = values.split(b'GGML_TABLE_END()', 1)[0].strip()
    return (data[start:data.index(b'\n}', start) + 2] +
            b'\nconstexpr int book[] = {' + values + b'};\n')


def metrics(name, sass, log):
    # Only the straight-line entry through EXIT; omit the dead BRA and padding.
    body = sass.split(f'\n.text.{name}:', 1)[1].split('\n\t.section', 1)[0]
    counts = Counter()
    for line in body.splitlines():
        if '/*' not in line:
            continue
        match = re.match(r'\s*/\*([0-9a-f]+)\*/\s+([A-Z0-9_]+)', line)
        if not match or int(match[1], 16) != 16 * counts.total() or match[2] in ('BRA', 'CALL', 'RET'):
            raise ValueError(f'Unexpected SM86 instruction: {line}')
        counts[match[2]] += 1
        if match[2] == 'EXIT':
            break
    else:
        raise ValueError(f'Missing EXIT in {name}')
    resource = re.search(rf'Function properties for {name}\s+(\d+) bytes stack frame, '
                         r'(\d+) bytes spill stores, (\d+) bytes spill loads\s+'
                         r'ptxas info\s+: Used (\d+) registers', log)
    if not resource:
        raise ValueError(f'Missing ptxas resource report for {name}')
    stack, stores, loads, registers = map(int, resource.groups())
    return dict(instructions=counts.total(), permutes=counts['PRMT'], registers=registers,
                stack_bytes=stack, spill_store_bytes=stores, spill_load_bytes=loads, opcodes=counts)


def screen(engine, work):
    (work / 'stock.cuh').write_bytes(stock_definition(engine))
    (work / SOURCE.name).write_bytes(SOURCE.read_bytes())
    env = dict(PATH=f'{BIN}:/usr/bin:/bin', HOME=str(work), TMPDIR=str(work),
               CUDA_VISIBLE_DEVICES='', LC_ALL='C')
    commands = []

    def run(*args):
        commands.append(list(map(str, args)))
        result = subprocess.run(args, cwd=work, env=env, text=True, capture_output=True)
        if result.returncode:
            raise SystemExit(f'{args[0]} failed ({result.returncode}): {result.stderr}')
        return result

    run(HOST, '-O2', '-std=c++17', '-x', 'c++', SOURCE.name, '-o', 'check')
    validation = json.loads(run('./check').stdout)
    build = run(BIN / 'nvcc', '-std=c++17', '-arch=sm_86', '-O3', '--allow-unsupported-compiler',
                '-D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS', '-Xcompiler=-include', f'-Xcompiler={COMPAT}',
                '--expt-relaxed-constexpr', '-Xptxas=-v', '-cubin', SOURCE.name, '-o', 'unpack.cubin')
    sass = run(BIN / 'nvdisasm', '-c', 'unpack.cubin').stdout
    inputs = [Path(__file__), SOURCE, COMPAT, HOST, BIN / 'nvcc', BIN / 'ptxas', BIN / 'nvdisasm']
    digests = {HEADER: HEADER_SHA, TABLE: hashlib.sha256((engine / TABLE).read_bytes()).hexdigest()}
    for path in inputs:
        with path.open('rb') as stream:
            digests[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {
        'scope': 'sm_86, static SASS through EXIT including common I/O, 32 IQ4_XS values/thread; '
                 'host PRMT model only, no GPU execution or speed measurement',
        'rationale': 'Use PRMT sign-fill to zero two positive delta terms for upper codes; '
                     'replace the table merge selector with a carry-free packed addition.',
        'input_sha256': digests,
        'commands': commands,
        'host_validation': validation,
        'stock': metrics('stock', sass, build.stderr),
        'candidate': metrics('candidate', sass, build.stderr),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not out.is_dir() or any(out.iterdir()):
        parser.error('OUTPUT_DIR must exist and be empty')
    with tempfile.TemporaryDirectory(dir=out) as work:
        report = screen(args.engine_dir, Path(work))
    with (out / 'ptx.json').open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write('\n')


if __name__ == '__main__':
    main()
