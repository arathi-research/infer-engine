"""Offline SM86 codegen screen only. Never starts the probe or opens a device.

Use --cuda-root TOOLKIT --output NEW_DIRECTORY. A successful build writes
metadata.json even if the split was folded away. Require distinct lowering,
then confirm Q4_K tensors and actual MMVQ dispatch before interpreting it:
b13559 mmvq.cu selects vec_dot_q4_K_q8_1; MMQ/tensor cores are not this path.
Only the external exclusive owner may start ptx_probe --execute (R/G/D byte
handshake, one JSON line before D). No arguments runs just the CPU oracle.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

SOURCE = Path(__file__).with_name('ptx_probe.cu').resolve()
SYMBOLS = ('q4k_intrinsic', 'q4k_split')
FLAGS = ('-O3', '-std=c++17', '-gencode=arch=compute_86,code=sm_86', '-Xptxas=-v')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect(sass, resources):
    """Check accumulator operands, not instruction ordering or register names."""
    for dump in (sass, resources):
        if set(re.findall(r'^\s*arch\s*=\s*(\w+)', dump, re.M)) != {'sm_86'}:
            raise ValueError('expected only SM86 code')
    kernels = {}
    for symbol in SYMBOLS:
        sections = re.findall(rf'^\s*Function\s*:\s*{symbol}\s*$(.*?)(?=^\s*Function\s*:|\Z)',
                              sass, re.M | re.S)
        usage = re.findall(rf'^\s*Function\s+{symbol}:\s*$(.*?)(?=^\s*Function\s+|\Z)',
                           resources, re.M | re.S)
        if len(sections) != 1 or len(usage) != 1:
            raise ValueError(f'missing or ambiguous symbol: {symbol}')
        fields = {k: int(v) for k, v in re.findall(r'([A-Z]+):\s*(\d+)', usage[0])}
        if not {'REG', 'STACK', 'SHARED', 'LOCAL'} <= fields.keys() or not fields['REG']:
            raise ValueError(f'incomplete resources: {symbol}')
        instructions = re.findall(r'^\s*/\*[\da-fA-F]+\*/\s*([^;\n]+);', sections[0], re.M)
        if not instructions:
            raise ValueError(f'missing SASS: {symbol}')
        code = [' '.join(line.split()).replace('.reuse', '') for line in instructions]
        dots = [line for line in code if line.startswith('IDP.4A.S8.S8 ')]
        independent = sum(line.endswith(', RZ') for line in dots)
        kernels[symbol] = dict(resources=fields, instructions=len(code), signed_dp4a=len(dots),
                               zero_accumulators=independent, dot_sites=dots,
                               local_sites=sum(bool(re.search(r'\b(?:LDL|STL)\b', line)) for line in code),
                               code_sha256=hashlib.sha256('\n'.join(code).encode()).hexdigest())
    control, split = (kernels[s] for s in SYMBOLS)
    if control['code_sha256'] == split['code_sha256']:
        verdict = 'reject_identical_sass'
    elif any(k['signed_dp4a'] != 8 or k['zero_accumulators'] != expected
             for k, expected in ((control, 4), (split, 6))):
        verdict = 'reject_unproven_split'
    elif any(k['local_sites'] or k['resources']['LOCAL'] or k['resources']['STACK']
             for k in kernels.values()):
        verdict = 'reject_local_memory'
    else:
        verdict = 'distinct_codegen_only'
    return kernels, verdict


def build(cuda_root, output, gcc15_compat=None, cuobjdump=None):
    tools = cuda_root.resolve(strict=True) / 'bin'
    nvcc = tools / 'nvcc'
    dump = (cuobjdump or tools / 'cuobjdump').resolve(strict=True)
    flags = list(FLAGS)
    header_sha256 = None
    if gcc15_compat is not None:
        header = gcc15_compat.resolve(strict=True)
        header_sha256 = digest(header)
        flags.extend(('--allow-unsupported-compiler', '-D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS',
                      '-Xcompiler=-include', f'-Xcompiler={header}'))
    output = output.resolve()
    output.mkdir(mode=0o700)

    def run(tool, *args, stdout=subprocess.PIPE):
        return subprocess.run([tool, *args], cwd=output, check=True, text=True,
                              stdout=stdout, stderr=subprocess.STDOUT, timeout=90,
                              env={'PATH': f'{tool.parent}:/usr/bin:/bin', 'LC_ALL': 'C',
                                   'CUDA_VISIBLE_DEVICES': '', 'TMPDIR': str(output)}).stdout

    binary = output / 'ptx_probe'
    version = run(nvcc, '--version')
    with (output / 'ptxas.log').open('w') as log:
        run(nvcc, *flags, SOURCE, '-o', binary, stdout=log)
    if gcc15_compat is not None:
        # Bind the header by content, not by a private filesystem path.
        flags[-1] = '-Xcompiler=<gcc15-compat>'
    sass = run(dump, '--dump-sass', binary)
    resources = run(dump, '--dump-resource-usage', binary)
    (output / 'probe.sass').write_text(sass)
    (output / 'resources.txt').write_text(resources)
    kernels, verdict = inspect(sass, resources)
    metadata = dict(scope='b13559_q4k_mmvq_integer_lane', cuda_executed=False,
                    source_sha256=digest(SOURCE), binary_sha256=digest(binary),
                    nvcc=version.strip(), cuobjdump=run(dump, '--version').strip(),
                    gcc15_compat_sha256=header_sha256, flags=flags, kernels=kernels, verdict=verdict)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gcc15-compat', type=Path, help='CUDA 12 compatibility header for GCC 15')
    parser.add_argument('--cuobjdump', type=Path, help='alternate cuobjdump with sibling nvdisasm')
    args = parser.parse_args()
    print(json.dumps(build(**vars(args)), sort_keys=True))
