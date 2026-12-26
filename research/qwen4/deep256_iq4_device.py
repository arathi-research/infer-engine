#!/usr/bin/env python3
"""Build the isolated SM86 unpack gate without opening a device or running it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess

import deep256_iq4_ptx as ptx
from deep256_rows_build import ROOT

ENGINE = ROOT / 'strata/repo/engine'
TABLE_SHA = '4fdfec7553436c5c9e439540b523301c197cc480b23743529a0760c9fd7e95af'
SOURCE = Path(__file__).with_suffix('.cu')
CUDA = ptx.BIN.parent
TARGET = CUDA / 'targets/x86_64-linux'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(work):
    work.mkdir(mode=0o700)
    if digest(ENGINE / ptx.TABLE) != TABLE_SHA:
        raise SystemExit(f'Expected {ptx.TABLE} from 3c7556d8 ({TABLE_SHA})')
    (work / 'stock.cuh').write_bytes(ptx.stock_definition(ENGINE))
    for source in (SOURCE, ptx.SOURCE):
        (work / source.name).write_bytes(source.read_bytes())
    sources = [Path(__file__), Path(ptx.__file__), work / SOURCE.name, work / ptx.SOURCE.name,
               work / 'stock.cuh', ENGINE / ptx.HEADER, ENGINE / ptx.TABLE, ptx.COMPAT,
               TARGET / 'include/cuda_runtime.h', TARGET / 'include/cuda_runtime_api.h']
    tools = [ptx.HOST, *(ptx.BIN / tool for tool in ('nvcc', 'cudafe++', 'ptxas', 'fatbinary', 'nvlink')),
             CUDA / 'nvvm/bin/cicc', TARGET / 'lib/libcudart_static.a', TARGET / 'lib/libcudadevrt.a']
    inputs = {path.name: digest(path) for path in sources + tools}
    env = dict(PATH=f'{ptx.BIN}:/usr/bin:/bin', HOME=str(work), TMPDIR=str(work),
               CUDA_VISIBLE_DEVICES='', LC_ALL='C')
    commands = []

    def run(*args):
        commands.append(list(map(str, args)))
        result = subprocess.run(args, cwd=work, env=env, text=True, capture_output=True)
        if result.returncode:
            raise SystemExit(f'{args[0]} failed ({result.returncode}): {result.stderr}')
        return result.stdout.strip()

    versions = {tool.name: run(tool, '--version') for tool in (ptx.HOST, ptx.BIN / 'nvcc')}
    run(ptx.HOST, '-O2', '-std=c++17', '-x', 'c++', ptx.SOURCE.name, '-o', 'check')
    validation = json.loads(run('./check'))
    run(ptx.BIN / 'nvcc', '-ccbin', ptx.HOST, '-std=c++17', '-arch=sm_86', '-O3',
        '--allow-unsupported-compiler', '-D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS',
        '-Xcompiler=-include', f'-Xcompiler={ptx.COMPAT}', '--expt-relaxed-constexpr',
        '--cudart=static', SOURCE.name, '-o', 'unpack')
    report = dict(sources=list(map(str, sources)), tools=list(map(str, tools)), versions=versions,
                  input_sha256=inputs, commands=commands, env=env, host_validation=validation,
                  unpack_sha256=digest(work / 'unpack'))
    with (work / 'build.json').open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if (run.parent != ROOT / 'optimization' or not run.name.startswith('epoch59-') or
            not run.is_dir() or stat.S_IMODE(run.stat().st_mode) != 0o700 or run.stat().st_uid != os.getuid()):
        parser.error('RUN must be an existing private epoch59- directory (mode 0700)')
    build(run / 'device')


if __name__ == '__main__':
    main()
