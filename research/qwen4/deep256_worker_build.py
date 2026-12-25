"""Build the epoch 31 diagnostic on infer. No device access or worker launch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess


HERE = Path(__file__).resolve().parent
OPT = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
STOCK = OPT / 'epoch13-qual-rNWU8A5e/stock-build'
STRATA = Path.home() / 'dev/Strata'
PIN = 'fcb3e827746e5fafd93d7e6e99b90a1c5a849432'
CUDA = Path.home() / 'app/deps/usr/local/cuda-12.8'
TARGET = CUDA / 'targets/x86_64-linux'
CXX = '/usr/bin/g++'
TOOLS = (CXX, '/usr/libexec/gcc/x86_64-linux-gnu/15/cc1plus', '/usr/bin/as', '/usr/bin/ld')

# Pin the exact epoch 13 q4_lite archives and their build records. Neither Ninja
# nor any commands from the stock directory are executed, even after validation.
STOCK_SHA = {
    'CMakeCache.txt': '3f873c8007de6affa2738a47b145afb4a5f8b08629916af7eae8ebd5452a4ee6',
    'compile_commands.json': 'ca38def3294ec952b3e662ca1fe6ced50a7e5d61321bd4150dbd94f372c673e4',
    'build.ninja': '1c69e9ecf8ab8e4fa99529f47ce42ef39423778dc052b232e8eb0ba5b6902076',
    'CMakeFiles/rules.ninja': 'd3210154e9ba5bf6e78f9af9e11a660e389f11c2f1addfa39412ac5dd88db87e',
    'libstrata_core.a': 'd301d76c96ecf67d01c12b5bc13abf3ebf59254a94dd3fec3f767b1ee0b08b7d',
    'libstrata_engine.a': '365c0ebccd24577a4389304bfdea767574bc078e4b3b729f55f8f1e4e2a8a773',
    'libstrata_kernels.a': 'ba30473627bc8d5fcb598dca7e9c2fb1fd48d4153619b1c6193f613f96cf79f1',
    'libstrata_kernels_cpu.a': '201afa646b8e36857dfefa0e44aea41ffb47f49f19914ffcd11a19c793aa7f33',
    'libstrata_pf_fp4.a': '53e8a7e2b5baf316c72a1031b04dfa318d467080e24c8533de108e4de590fed7',
    'libstrata_pf_own.a': '3e7b406e5de6c69ce30639c3e086c0d0fd45fcfaa2ce672105c284808af39bd9',
    'libstrata_prefill.a': '0ad24edf578dec9c4285b40163116978c0142eb92ab88dce83ee774ad4cdb74b',
    'libstrata_quant.a': 'c064ebbe2129c119ec8e508d48c7f68ccdf71ce1f9c710cc9da1f0957c73577b',
    'libstrata_qwen35.a': '6657fbf23d2194670562a9a458fd479d08cc44216d719af19d07ff586b0fb9c9',
    'libstrata_spec.a': '7ed7323e1b06771a3386f503b9fbf6fbae6dc87a91106dfc5a36a9c9a20c53ec',
    'ggml/src/libggml-base.a': '56ee78dc833cb18d06dab2344988d137e71f9d5bb2661cfe708510da4510af2b',
    'ggml/src/libggml-cpu.a': '720199c915c796a1a58e2c6bda02929d7391c95b2a2a34756568fad631d4de5d',
}
UNITS = ('checkpoint', 'native', 'worker', 'worker_state', 'worker_io')
PATCHES = {
    'deep256_worker_generate.patch': 'engine/src/program/generate.cpp',
    'deep256_worker_verify.patch': 'engine/src/core/verify.cpp',
}


def _sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _private(path, mode):
    info = path.lstat()
    if (path.resolve(strict=True) != path or info.st_uid != os.getuid() or info.st_mode != mode
            or (stat.S_ISREG(mode) and info.st_nlink != 1)):
        raise ValueError(f'unsafe replay path: {path.name}')


def validate_run(run: Path) -> None:
    if run.parent != OPT or not re.fullmatch(r'epoch(?:31|33|35|37)-[A-Za-z0-9]{8}', run.name):
        raise ValueError('expected a registered private replay run under optimization')
    _private(run, stat.S_IFDIR | 0o700)


def _commands():
    flags = ['-DSTRATA_CUBLASLT_MXFP8=1', '-DSTRATA_HAVE_DFLASH2=1', '-DSTRATA_NATIVE_EXPERTS=1',
             '-DSTRATA_OWN_CPU_QUANT=1', '-DSTRATA_Q6K_EXPERTS=1', '-DSTRATA_VERIFY_MAX_T=8',
             '-DSTRATA_VERSION="0.1.73"', '-Igenerated', '-Iengine/include',
             '-Iengine/third_party/strata-ggml/ggml/include', '-Ireplay', '-isystem', str(TARGET/'include'),
             '-O3', '-DNDEBUG', '-std=c++20', '-Wall', '-Wextra']
    program = ['-DSTRATA_HAVE_QWEN35=1', '-DSTRATA_PREFILL_FUSED=1']
    sources = ['engine/src/program/generate.cpp', 'engine/src/core/verify.cpp',
               *(f'replay/deep256_{unit}.cpp' for unit in UNITS)]
    objects = [Path(source).stem + '.o' for source in sources]
    for source, obj in zip(sources, objects):
        extra = [] if obj == 'verify.o' else program
        yield [CXX, *flags, *extra, '-MM', '-MF', obj+'.d', source]
        yield [CXX, *flags, *extra, '-c', source, '-o', obj]

    # Keep the stock link order, including repeated libraries. The explicitly
    # linked verify.o satisfies references before the stock archive is scanned.
    # The driver stub is a link input only; never put it on the runtime path.
    lib = CUDA / 'lib64'
    yield [CXX, '-O3', '-DNDEBUG', *objects, '-o', 'strata', f'-L{TARGET}/lib/stubs', f'-L{TARGET}/lib',
           f'-Wl,-rpath,{lib}', 'libstrata_engine.a', 'libstrata_prefill.a', 'libstrata_spec.a',
           f'{lib}/libcudart.so', 'libstrata_qwen35.a', 'libstrata_prefill.a', 'libstrata_engine.a',
           f'{lib}/libcublas.so', f'{lib}/libculibos.a', f'{lib}/libcublasLt.so', 'libstrata_pf_own.a',
           f'{TARGET}/lib/stubs/libcuda.so', 'libstrata_kernels.a', 'libstrata_core.a', 'libstrata_pf_fp4.a',
           f'{lib}/libcudart.so', '-ldl', '/usr/lib/x86_64-linux-gnu/librt.a', 'libstrata_kernels_cpu.a',
           'ggml/src/libggml-cpu.a', 'ggml/src/libggml-base.a', '-lm', 'libstrata_quant.a',
           '-lcudadevrt', '-lcudart', '-l:libcrypto.so.3']


def _provenance():
    files = [f'deep256_{unit}.{ext}' for unit in UNITS for ext in ('hpp', 'cpp')]
    files.extend(PATCHES)
    files.append('deep256_worker_build.py')
    if (HERE/'deep256_worker_verify.hpp').exists():
        files.append('deep256_worker_verify.hpp')
    return dict(strata=PIN, geometry='q4_lite', stock=STOCK_SHA, commands=list(_commands()),
                sources={name: _sha(HERE/name) for name in files},
                tools={name: _sha(Path(name)) for name in TOOLS})


def _receipt(provenance, binary):
    identity = dict(binary=_sha(binary), provenance=provenance)
    encoded = json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()
    return dict(build=hashlib.sha256(encoded).hexdigest(), **identity)


def verify(run: Path) -> dict:
    validate_run(run)
    _private(run/'build', stat.S_IFDIR | 0o700)
    _private(run/'build/strata', stat.S_IFREG | 0o500)
    _private(run/'build.json', stat.S_IFREG | 0o400)
    expected = _receipt(_provenance(), run/'build/strata')
    if json.loads((run/'build.json').read_text()) != expected:
        raise ValueError('replay build drift')
    return expected


def build(run: Path) -> Path:
    validate_run(run)
    if any(run.iterdir()) or shutil.disk_usage(run).free < 17 << 30:
        raise ValueError('need empty run and 1 GiB workspace above disk reserve')
    work = run/'build'
    work.mkdir(mode=0o700)
    env = dict(PATH='/usr/bin:/bin', LC_ALL='C', HOME=str(work), TMPDIR=str(work),
               GIT_CONFIG_NOSYSTEM='1', CUDA_VISIBLE_DEVICES='', CUDA_CACHE_DISABLE='1')

    def execute(*args):
        subprocess.run(['/usr/bin/nice', '-n', '15', *args], cwd=work, env=env, umask=0o077,
                       stdin=subprocess.DEVNULL, check=True)

    provenance = _provenance()
    # Snapshot inputs before use so a later change cannot slip into the link.
    for parent, paths, dest in ((STOCK, STOCK_SHA, work), (HERE, provenance['sources'], work/'replay')):
        for name, digest in paths.items():
            target = dest/name
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with (parent/name).open('rb') as src, target.open('xb') as out:
                shutil.copyfileobj(src, out)
            target.chmod(0o400)
            if _sha(target) != digest:
                raise ValueError(f'build input drift: {name}')

    archive = work/'source.tar'
    execute('git', '--no-replace-objects', '-C', STRATA, 'archive', '--output', archive,
            PIN, 'engine', 'LICENSE', 'notices')
    execute('tar', '-xf', archive)
    archive.unlink()
    for patch, source in PATCHES.items():
        path = work/source
        before = _sha(path)
        # Restrict each overlay to its translation unit, never the headers.
        execute('git', 'apply', '--recount', f'--include={source}', work/'replay'/patch)
        if path.resolve(strict=True) != path or _sha(path) == before:
            raise ValueError(f'missing or invalid instrumentation: {source}')
    geometry = work/'generated/strata/core/geometry_selected.hpp'
    geometry.parent.mkdir(parents=True)
    geometry.write_text('#pragma once\n#include <strata/core/geometries/q4_lite.hpp>\n')
    for command in provenance['commands']:
        execute(*command)
        if '-MF' in command:
            # Exclude toolchain/CUDA system headers. All project dependencies
            # must resolve into the private export, overlay or geometry tree.
            deps = work/command[command.index('-MF') + 1]
            rule = deps.read_text().replace('\\\n', ' ')
            for name in shlex.split(rule.split(':', 1)[1]):
                path = (work/name).resolve(strict=True)
                if not any(path.is_relative_to(work/root) for root in ('engine', 'replay', 'generated')):
                    raise ValueError('external replay source dependency')
    binary = work/'strata'
    binary.chmod(0o500)
    receipt = run/'build.json'
    with receipt.open('x') as out:
        json.dump(_receipt(provenance, binary), out, sort_keys=True)
        out.write('\n')
    receipt.chmod(0o400)
    return binary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(build(parser.parse_args().run))
