"""Private mode-8 sibling. Retain the stock symbol and the unmodified down kernel."""
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_matrix_score as score
import deep256_matrix_shapes as shapes
from deep256_native_build import Build
from deep256_panel import need
import deep256_sm86 as sm86

HERE = Path(__file__).resolve().parent
FIXTURE = HERE/'deep256_fused_ptx.cpp'
OVERLAY = HERE/'deep256_fused_ptx.patch'
DEFAULTS = '2eb1f8926cfa45a9b16b8ec24b551ee825ddbb43231ffe21ea769f66095902f2'
VERIFIER = '53b718be5192da474029e093c656a6e63b67b0b08ffca332b29ce1c1989595a0'


def build(run, census):
    guard.private(census, run.parent, 51)
    owner = Build(run, guard.FUSED, 52)
    cc, link = sm86.origin(owner)
    stage = owner.stage
    owner.bind(Path(__file__).resolve())
    core = owner.engine/'src/core'
    need(owner.bind(core/'nv_defaults.cpp') == DEFAULTS and owner.bind(core/'verify.cpp') == VERIFIER,
         'unapproved verifier or device defaults')
    for path in (census/'shapes.json', census/'gpu.mix'):
        guard.owned(path, mode=0o400)
    need(owner.bind(census/'shapes.json') == score.PROFILE and owner.bind(census/'gpu.mix') == score.GPU_MIX,
         'not the fixed public 51 GPU schedule')
    mix = stage/'gpu.mix'
    shapes.write(mix, (census/'gpu.mix').read_bytes())
    need(down._digest(mix) == score.GPU_MIX, 'GPU shape drift')
    candidate = stage/'iq_kernels.cu'
    original = owner.engine/down.CUDA_SOURCE
    owner.patch(original, OVERLAY, candidate)
    _, installed = owner.recipe(down.CUDA_SOURCE)
    obj = stage/Path(installed).name
    owner.compile([*owner.nvcc[:-4], '-I'+str(original.parent)], candidate, obj)
    archive = sm86.replace_member(owner, obj, owner.sm/installed)
    link[link.index(archive.name)] = str(archive)
    owner.compile([*cc, '-fno-fast-math', '-ffp-contract=off'], FIXTURE, stage/'probe.o')
    binary = sm86.link_probe(owner, link)
    (stage/'probe.o').unlink()
    image, sass = sm86.inspect(owner, obj, sm86.FUSED, 'fused')
    for path in (candidate, obj):
        path.chmod(0o400)
    manifest = owner.seal([binary, obj, candidate, archive, mix, sass], image=image)
    sm86.fused_sites(image['kernels'])
    return manifest
