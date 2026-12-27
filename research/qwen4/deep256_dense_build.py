"""Build the signed fragment diagnostic; link and inspect the shipped dense kernels unmodified."""
import hashlib
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_native_build import Build
from deep256_panel import need
import deep256_sm86 as sm86

FIXTURE = Path(__file__).with_name('deep256_dense_mma.cu').resolve()
STOCK = {
    'dense_i8_tc': ('b12b041db252675cb8383541174d27297c61227d3fb403db545fd899c961dacb',
                    '1f6f1376136bf83e1700b147ff0a1f1f7673d69774ae8071f95ead29782298da'),
    'native_mmvq': ('57f6f581fc940e21466b2f5479b5cf5c6c8b1208e6fcbe647d16f2c81e869690',
                    '89db47a490362a9a04b512f0ff03123e383e2e7bcbdb0fb91c748351ac2bdbf6'),
}
FRAGMENTS = {
    'probe': dict(mma='deep256_dense_mma_fragment', control='deep256_dense_dp4a_fragment'),
    'dense_i8_tc': {f'tc{n}': f'dense_i8_tc_decode_ksplit_kernelILi23ELi{n}EE' for n in (1, 2)},
    'native_mmvq': dict(quant='native_quantize_q8_1_kernelE', single='native_iq4_xs_mmvq_kernelILb1EE',
                        **{f'b6_{t}': f'IQ4XSTraitsELi{t}ELi2EE' for t in (4, 6, 8)}),
}


def verify(kernels):
    fields = {k: v for group in FRAGMENTS.values() for k, v in group.items()}
    need(kernels.keys() == fields.keys() and all(fields[key] in row['symbol'] for key, row in kernels.items()),
         'unmatched dense symbol set')
    need(kernels['mma']['IMMA'] and not kernels['mma']['dp4a'] and kernels['control']['signed_dp4a'] == 8 and
         all(kernels[k]['IMMA'] and kernels[k]['LDS'] and kernels[k]['STS'] and kernels[k]['SHARED']
             for k in ('tc1', 'tc2')) and all(kernels[k]['signed_dp4a'] for k in ('single', 'b6_4', 'b6_6', 'b6_8')),
         'missing signed dot, tensor instruction or shared staging')


def build(run):
    owner = Build(run, guard.DENSE, 53)
    _, link = sm86.origin(owner)
    owner.bind(Path(__file__).resolve())
    ar = down._tool('ar')
    owner.bind(ar)
    archive = owner.sm/'libstrata_kernels.a'
    objects = {'probe': owner.stage/'probe.o'}
    for stem, (src, code) in STOCK.items():
        path = 'src/kernels/cuda/'+stem+'.cu'
        flags, target = owner.recipe(path)
        obj = owner.sm/target
        expected = owner.nvcc[:-4].copy()
        if stem == 'native_mmvq':
            expected.insert(expected.index('-x'), '--use_fast_math')
        need(flags[:-4] == expected and owner.bind(owner.engine/path) == src and
             owner.bind(obj) == code == hashlib.sha256(owner.call([ar, 'p', archive, obj.name])).hexdigest(),
             'changed stock dense weights format, compiler or routing')
        objects[stem] = obj
    probe = objects['probe']
    owner.compile(owner.nvcc[:-4], FIXTURE, probe)
    binary = sm86.link_probe(owner, link)
    probe.chmod(0o400)
    outputs = [binary, probe]
    kernels, images = {}, {}
    for name, obj in objects.items():
        image, selected = sm86.inspect(owner, obj, FRAGMENTS[name], name)
        outputs.append(selected)
        kernels.update(image['kernels'])
        images[name] = image['image']
    manifest = owner.seal(outputs, image=dict(kernels=kernels, images=images))
    verify(kernels)
    return manifest
