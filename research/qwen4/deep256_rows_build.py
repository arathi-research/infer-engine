#!/usr/bin/env python3
"""CPU-only, one-TU SM86 trials against the frozen deep256 build. No service or device access."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess


ROOT = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial')
TOOLS = ROOT / 'strata/build/tools'
CUDA = Path.home() / 'app/deps/usr/local/cuda-12.8'
CUOBJDUMP = Path.home() / '.local/bin/cuobjdump'
SOURCE = 'engine/src/kernels/cuda/qsa_select.cu'
VARIANTS = ('wave164', 'wave328', 'exact')
LINK_INPUTS = {
    'qsa_rows_bench': '837fcfbee3bb5c841ebfad6ed23182028884dcf8ee402798ad0f74c671e753c8',
    'strata': '85ed4d3e937fc9e4f07533ce08e6c1ac1cda19650a4bc0a4015b9646ed78dcc7',
}


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def pin(data, digest):
    require(hashlib.sha256(data).hexdigest() == digest, f'frozen input changed (expected {digest})')


def variant(text, name):
    if name == 'exact':
        # Only the single-slot kernel is launched with nq == NQ. Slot groups may be partial.
        old = 'block_scores_rows_body<NQ>(pooled, dead, q_idx, steps, nq, max_blocks, out);'
        require(text.count(old) == 1, 'unexpected single-slot body')
        return text.replace(old, old.replace('steps, nq,', 'steps, NQ >= 3 ? NQ : nq,'))
    # 82 SMs x 3 resident CTAs (T3), or 2 CTAs (T4, one or two waves).
    # The unchanged warp loop advances by gridDim.x * SCORE_WARPS.
    for t, blocks in ((3, 246), (4, int(name[4:]))):
        launch = f'block_scores_rows_kernel<{t}><<<256,'
        require(text.count(launch) == 1, 'unexpected rows launch')
        text = text.replace(launch, launch.replace('256', str(blocks)))
    return text


def link_command(build, target):
    line = subprocess.check_output(['ninja', '-t', 'commands', target], cwd=build, text=True).splitlines()[-1]
    args = shlex.split(line.removeprefix(': && ').removesuffix(' && :'))
    require(args[0] == '/usr/bin/g++' and args[args.index('-o') + 1] == target, 'unexpected link command')
    inputs = dict.fromkeys(x for x in args if x.endswith(('.o', '.a')) and not x.startswith('/'))
    hashes = subprocess.check_output(['sha256sum', *inputs], cwd=build)
    pin(hashes, LINK_INPUTS[target])
    return args, hashes


def link(args, stage):
    # Resolve qsa_select symbols before the static archive, without rebuilding or mutating it.
    args = args.copy()
    args[args.index('-o') + 1] = str(stage / args[args.index('-o') + 1])
    args.insert(args.index('libstrata_kernels.a'), str(stage / 'qsa_select.cu.o'))
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('variants', choices=VARIANTS, nargs='+')
    opts = parser.parse_args()
    os.umask(0o077)
    run = opts.run
    require(run.parent == ROOT / 'optimization' and re.fullmatch(r'deep256-\d{8}T\d{6}Z', run.name)
            and run == run.resolve(strict=True) and run.stat().st_uid == os.getuid()
            and run.stat().st_mode & 0o777 == 0o700, 'expected private deep256 run')
    out = run / 'row-opt'
    out.mkdir(exist_ok=True)
    require(out.resolve() == out and out.stat().st_uid == os.getuid() and out.stat().st_mode & 0o777 == 0o700,
            'unsafe stage')
    require(shutil.disk_usage(out).free >= (16 << 30) + (350 << 20), 'disk reserve')
    os.environ.clear()
    os.environ.update(PATH=f'{TOOLS}/bin:{CUDA}/bin:/usr/bin:/bin', PYTHONPATH=str(TOOLS),
                      LD_LIBRARY_PATH=f'{CUDA}/lib64', CUDA_VISIBLE_DEVICES='', HOME=str(out),
                      TMPDIR=str(out), PYTHONDONTWRITEBYTECODE='1', LC_ALL='C', CCACHE_DISABLE='1')
    build = run / 'build'
    source = run / 'src' / SOURCE
    original = source.read_bytes()
    pin(original, '2583861ce8ac9c08febe1f73aa01f5ea3e41d46a3e70977755369521954207d6')
    db = (build / 'compile_commands.json').read_bytes()
    pin(db.replace(bytes(run), b'$RUN'), 'ab464a85abbbfa2f9a958202c6bb047c5b0645685e594434c68ae8901a39d588')
    pin((build / 'build.ninja').read_bytes().replace(bytes(run), b'$RUN'),
        '1f8dfc8c74e2272cc49fb48bd7990513d963bec63bbb6543b756f416603e38e7')
    row, = (r for r in json.loads(db) if r['file'] == str(source))
    bench, bench_hashes = link_command(build, 'qsa_rows_bench')
    server, server_hashes = link_command(build, 'strata')
    inputs = subprocess.check_output(['sha256sum', Path(__file__).resolve(), source, build / 'compile_commands.json',
                                      build / 'build.ninja', CUDA / 'bin/nvcc', CUDA / 'bin/ptxas', CUDA / 'bin/nvdisasm',
                                      CUOBJDUMP, ROOT / 'strata/build/nvcc12-gcc15-compat.hpp', '/usr/bin/g++'])
    original = original.decode()
    for name in opts.variants:
        stage = out / name
        stage.mkdir()
        (stage / 'inputs.sha256').write_bytes(inputs + bench_hashes + server_hashes)
        changed = variant(original, name)
        src = stage / source.name
        src.write_text(changed)
        (stage / 'kernel.patch').write_text(''.join(difflib.unified_diff(
            original.splitlines(True), changed.splitlines(True), 'a/' + SOURCE, 'b/' + SOURCE)))
        args = shlex.split(row['command'])
        args[args.index(str(source))] = str(src)
        args[args.index('-o') + 1] = str(stage / 'qsa_select.cu.o')
        args.append('-Xptxas=-v')
        cmd = link(bench, stage)
        (stage / 'commands.log').write_text(f'cd {build}\n{shlex.join(args)}\n{shlex.join(cmd)}\n')
        with (stage / 'ptxas.log').open('w') as log:
            subprocess.run(args, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run(cmd, cwd=build, check=True)
        subprocess.run([CUOBJDUMP, '-xelf', 'all', 'qsa_select.cu.o'], cwd=stage, check=True)
        cubin, = stage.glob('*.sm_86.cubin')
        with (stage / 'qsa_select.sass').open('w') as sass:
            subprocess.run(['nvdisasm', cubin], stdout=sass, cwd=stage, check=True)
        (stage / 'link-strata.sh').write_text(
            f'#!/bin/bash\nset -euo pipefail\numask 077\ncd {stage}\nsha256sum -c --quiet outputs.sha256\n'
            f'cd {build}\nsha256sum -c --quiet {stage}/inputs.sha256\nexport TMPDIR={stage}\n'
            f'[[ ! -e {stage}/strata && ! -L {stage}/strata ]]\n{shlex.join(link(server, stage))}\n'
            f'sha256sum {stage}/strata\n')
        manifest = subprocess.check_output(['sha256sum', *sorted(p.name for p in stage.iterdir())], cwd=stage)
        (stage / 'outputs.sha256').write_bytes(manifest)
        print(name, hashlib.sha256(manifest).hexdigest(), stage / 'outputs.sha256', flush=True)
        for line in manifest.decode().splitlines():
            if line.endswith(('kernel.patch', 'qsa_select.cu.o', 'qsa_rows_bench')):
                print(line, flush=True)


if __name__ == '__main__':
    main()
