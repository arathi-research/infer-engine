#!/usr/bin/env python3
"""Reproduce helpfix, replace one CPU archive member and check native IQ4_XS outputs offline."""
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

from deep256_iq4_screen import ENGINE, SOURCES
from deep256_rows_build import CUDA, ROOT, TOOLS, pin, require

BUILD = TOOLS.parent
SM = BUILD / 'sm86'
HELP = BUILD / 'helpfix'
NINJA = TOOLS / 'bin/ninja'
DB = SM / 'compile_commands.json'
SOURCE = ENGINE / 'src/kernels/cpu/iq_avx2.cpp'
CPU = 'libstrata_kernels_cpu.a'
SCREEN = Path(__file__).with_name('deep256_iq4_avx.cpp').resolve()
PROBE = Path(__file__).with_suffix('.cpp').resolve()
PINS = {
    HELP / 'relink.sh': 'b9e6db671e72db526af26ca885342a32665b06cbe85e5129115a2e3ee2c3cf63',
    HELP / 'generate.o': 'd2c4a6716d43d502229d0cecad2f75c833017d50d351787350a4fad505dbe403',
    HELP / 'strata': '154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3',
    DB: '7d5e3562ab0d6f7adc915d1944865bc9ec0be1c3203dd72622213117f29fbe47',
    SM / 'build.ninja': 'c30aa725dad69dfc19a4f8c96aa2097666b5389f804305f19f35eae2aff61324',
    NINJA: '696f9628a79d9ce50314cf9556d7cd1a1d1ec52b8fd52828f6f9db1719565b67',
    SCREEN: 'eb59001492e58741ce26d3fd487fa6d59f005645e2abfa76be65a9dd7ca5432b',
    **{ENGINE / path: value for path, value in SOURCES.items()},
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def patch(out):
    # Both files are pinned. Transplant the screened body, not its extra type or harness.
    old, screen = SOURCE.read_text(), SCREEN.read_text()
    start = old.index('    static inline void decode(', old.index('template <> struct Fmt32<23>'))
    new = old[:start] + screen[screen.index('    static inline void decode('):screen.index('\n};')] + old[old.index('\n};', start):]
    path = str(SOURCE.relative_to(ENGINE.parent))
    (out / 'kernel.patch').write_text(''.join(difflib.unified_diff(
        old.splitlines(True), new.splitlines(True), 'a/' + path, 'b/' + path)))
    (out / SOURCE.name).write_text(new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    run = parser.parse_args().run
    os.umask(0o077)
    require(run.parent == ROOT / 'optimization' and re.fullmatch(r'epoch59-[A-Za-z0-9]{8}', run.name)
            and run == run.resolve(strict=True) and run.is_dir() and run.stat().st_uid == os.getuid()
            and run.stat().st_mode & 0o777 == 0o700, 'private epoch59 directory required')
    require(shutil.disk_usage(run).free >= (16 << 30) + (350 << 20), 'disk reserve')
    out = run / 'native'
    out.mkdir()
    env = dict(PATH='/usr/bin:/bin', HOME=str(out), TMPDIR=str(out), LC_ALL='C', CCACHE_DISABLE='1',
               LD_LIBRARY_PATH=str(CUDA / 'lib64'), CUDA_VISIBLE_DEVICES='')
    prefix = ['taskset', '-c', '16-27', 'nice', '-n', '19', 'ionice', '-c', '3', 'bwrap', '--die-with-parent',
              '--unshare-net', '--unshare-pid', '--ro-bind', '/', '/', '--dev', '/dev', '--tmpfs', '/sys',
              '--proc', '/proc', '--bind', str(out), str(out)]
    commands = []

    def call(*args):
        cmd = list(map(str, args))
        commands.append(cmd)
        return subprocess.check_output(prefix + cmd, env=env, cwd=SM)

    inputs = {str(p): digest(p) for p in [*PINS, Path(__file__).resolve(), PROBE, Path('/usr/bin/g++'), Path('/usr/bin/ar')]}
    for path, expected in PINS.items():
        require(inputs[str(path)] == expected, f'frozen input changed: {path}')
    records = json.loads(DB.read_text())

    def record(src):
        row, = (r for r in records if r['file'] == str(src))
        require(Path(row['directory']) == SM, 'unexpected build directory')
        return row

    row = record(SOURCE)
    obj = SM / row['output']
    cc = shlex.split(row['command'])
    require(cc[-4:] == ['-o', row['output'], '-c', str(SOURCE)], 'unexpected compile command')
    ld = shlex.split(call(NINJA, '-C', SM, '-t', 'commands', 'strata').decode().splitlines()[-1])
    require(ld[:2] == [':', '&&'] and ld[-2:] == ['&&', ':'] and ld.count(CPU) == 1
            and ld[ld.index('-o') + 1] == 'strata', 'unexpected link command')
    ld = ld[2:-2]
    ld[ld.index(record(ENGINE / 'src/program/generate.cpp')['output'])] = str(HELP / 'generate.o')
    archives = dict.fromkeys(x for x in ld if x.endswith('.a') and not x.startswith('/'))
    libs = [SM / x for x in archives] + [Path(x) for x in ld if x.endswith(('.so', '.a')) and x.startswith('/')]
    for path in [*libs, CUDA / 'lib64/libcudadevrt.a', obj]:
        inputs[str(path)] = digest(path)
    pin(''.join(f'{inputs[str(SM / x)]}  {x}\n' for x in archives).encode(),
        '4f4926b3e840098fd7ccb215913a48cec86d1478ee2022d7464cef397a22d884')

    def link(archive, target):
        args = ld.copy()
        args[args.index(CPU)] = archive
        args[args.index('-o') + 1] = target
        call(*args)

    link(CPU, out / 'baseline')
    require(digest(out / 'baseline') == PINS[HELP / 'strata'], 'helpfix link mismatch')
    stock = out / 'stock.o'
    call(*cc[:-4], '-o', stock, '-c', SOURCE)
    require(digest(stock) == inputs[str(obj)] == hashlib.sha256(call('ar', 'p', CPU, obj.name)).hexdigest(),
            'stock IQ object mismatch')
    patch(out)
    candidate = out / obj.name
    call(*cc[:-4], '-iquote', SOURCE.parent, '-o', candidate, '-c', out / SOURCE.name)
    require(digest(candidate) != digest(stock), 'unchanged object')
    # Replace in place in a private archive, preserving the original member order and link position.
    archive = out / CPU
    shutil.copyfile(SM / CPU, archive)
    call('ar', 'r', archive, candidate)
    members = call('ar', 't', CPU).splitlines()
    require(members.count(obj.name.encode()) == 1 and call('ar', 't', archive).splitlines() == members
            and hashlib.sha256(call('ar', 'p', archive, obj.name)).hexdigest() == digest(candidate), 'bad replacement')

    results = {}
    for arm, lib in [('stock', CPU), ('candidate', archive)]:
        binary = out / f'probe-{arm}'
        call(*cc[:-4], '-o', binary, PROBE, lib, 'libstrata_quant.a')
        for isa in ('avx2', 'vnni'):
            data = call('env', 'STRATA_IQ_MT_MIN=1', f'STRATA_NO_AVXVNNI={int(isa == "avx2")}', binary, isa)
            require(len(data) == 5 * 512 * 4, 'incomplete native gate/up output')
            for nt, values in [(1, data[:2048]), (4, data[2048:])]:
                key = f'{isa}_t{nt}'
                h = hashlib.sha256(values).hexdigest()
                require(results.setdefault(key, h) == h, f'native parity failure: {key}')
    link(archive, out / 'strata')
    outputs = {p.name: digest(p) for p in sorted(out.iterdir())}
    require(outputs['strata'] != outputs['baseline'], 'replacement not linked')
    manifest = dict(cwd=str(SM), env=env, prefix=prefix, commands=commands, inputs=inputs,
                    outputs=outputs, native_gu_rows_sha256=results)
    (out / 'build.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Exact helpfix and IQ object; native gate/up parity AVX2 + AVX-VNNI T1/T4')
    print(outputs['strata'], out / 'strata')


if __name__ == '__main__':
    main()
