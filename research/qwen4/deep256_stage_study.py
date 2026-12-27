"""Private SM86 lowering and pre-barrier traffic comparison. No CUDA runtime calls."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_native_build import Build
import deep256_packed_census as census
from deep256_panel import need
import deep256_q8_stage as stage
import deep256_sm86 as sm86

CENSUS = '71827bb4b67bc765278746dd629f92816dc0cc83d8e9fb4874ede028199bcd96'


def prior(owner, run):
    guard.private(run, owner.stage.parent.parent, 59)
    path = run/'packed-census/build.json'
    guard.owned(path, mode=0o400)
    need(owner.bind(path) == CENSUS, 'unapproved projection census')
    manifest = down._json(path.read_bytes())
    down.verify_build(manifest)
    return manifest['result']


def sections(stream, rows):
    """Split actual compiler output at the CTA barrier; count static sites, not executed ops."""
    names = {r['symbol']: role for role, r in rows.items()}
    result, current = {}, None
    for line in stream:
        symbol = down._section(line)
        if symbol is not None:
            current = None
            if symbol in names:
                role = names[symbol]
                need(role not in result, 'duplicate staging section')
                current = result[role] = [Counter()]
        elif current is not None and (match := down._SITE.match(line)):
            op = match[2]
            if op.startswith('BAR.SYNC'):
                current.append(Counter())
            else:
                current[-1][op] += 1
    need(result.keys() == rows.keys() and all(len(parts) == 2 and all(parts) for parts in result.values()),
         'missing kernel or ambiguous staging barrier')
    return result


def lowering(parts, cooperative, lanes):
    load, body = parts
    # The compiler can peel or unroll either loop. Every stock body uses two 128-bit
    # quant stores, every candidate body one 32-bit store. Scales are separate.
    mem = Counter({k: v for k, v in load.items() if k.startswith(('LD', 'ST', 'CP'))})
    scales = sum(v for k, v in mem.items() if k in ('LDG.E.U16.CONSTANT', 'LDG.E.U16'))
    words = sum(v for k, v in mem.items() if k in ('LDG.E.CONSTANT', 'LDG.E'))
    expected = Counter({'STS': 2 if cooperative else 1, 'STS.128': 0 if cooperative else 2})
    need(scales > 0 and words == scales * (1 if cooperative else 8) and
         all(mem[op] == n*scales for op, n in expected.items()) and
         mem.total() == scales + words + scales*expected.total() and load['HADD2.F32'] == scales,
         'unsupported scale, load or shared-store lowering')
    dots = body['IDP.4A.S8.S8']
    shuffles = 6 * (lanes.bit_length()-1)
    need(dots > 0 and dots % 24 == 0 and dots//4 == body['FMUL.FTZ'] == body['FFMA.FTZ'] ==
         body['LDS.128'] == body['LDS'] and body['FADD.FTZ'] == body['SHFL.BFLY'] == shuffles and
         body['STG.E'] == 6 and not any(op.startswith('STS') for op in body), 'unexpected reduction or staging')
    return dict(pre_barrier=dict(mem), scale_conversions=scales, signed_dp4a=dots,
                contracted_adds=dots//4, xor_shuffles=shuffles, outputs=body['STG.E'])


def resources(regs, shared):
    """SM86 upper bound: 8 warps/CTA, registers rounded to 256 per warp, 1 KiB reserved per CTA."""
    rounded = 256*((regs+7)//8)*8
    smem = 1024+256*((shared+255)//256)
    return min(16, 1536//256, 65536//rounded, 102400//smem)


def assess(shapes, images, sections_by_arm):
    need(images['before'] == images['after'] and images['before']['image'] != images['candidate']['image'],
         'changed stock or unchanged candidate')
    symbols = census.fragments(shapes)
    report = {}
    for arm, image in images.items():
        rows = image['kernels']
        census.check_kernels(rows, symbols)
        report[arm] = {}
        for role, row in rows.items():
            need(row['SHARED'] == 0 and not row['IMMA'], 'unexpected static storage or matrix path')
            sites = lowering(sections_by_arm[arm][role], arm == 'candidate', int(role[3:]))
            need(row['dp4a'] == sites['signed_dp4a'] and row['chains'] == {'4': sites['contracted_adds']},
                 'changed dot chains')
            report[arm][role] = dict(sites, registers=row['REG'])
    need(report['before'] == report['after'], 'stock sites changed')
    models = []
    for k in sorted({s['k'] for s in shapes if s['format'] == 'Q8_0'}):
        role, = census.fragments([dict(k=k, format='Q8_0')])
        model = stage.model(k)
        a, b = model['stock'], model['candidate']
        need(all(y < x for x, y in zip(a['global_sectors'], b['global_sectors'], strict=True)) and
             b['shared_rounds']['4'] < a['shared_rounds']['16'], 'no strict staging gain')
        smem = model['proof']['activation_bytes'] + model['proof']['scale_bytes']
        bound = {arm: resources(data[role]['registers'], smem) for arm, data in report.items()}
        model.update(dynamic_shared=smem, cta_bound=bound)
        models.append(model)
    return dict(lowering=report, models=models,
                eligible=all(m['cta_bound']['candidate'] >= m['cta_bound']['before'] for m in models))


def study(run, source):
    owner = Build(run, 'q8-stage', 60)
    checked = prior(owner, source)
    shapes = checked['layout']['shapes']
    symbols = census.fragments(shapes)
    sm86.origin(owner)
    owner.bind(Path(__file__).resolve())
    owner.bind(Path(stage.__file__).resolve())
    installed, flags = census.installed(owner)
    candidate = owner.stage/installed.name
    cu, header = (owner.stage/Path(name).name for name in (census.SOURCE, census.Q8_HEADER))
    original = owner.engine/census.SOURCE
    files = [cu, header, candidate]
    images, instructions = {}, {}
    for arm in ('before', 'candidate', 'after'):
        if arm == 'candidate':
            shutil.copyfile(original, cu)
            header.write_text(stage.overlay((owner.engine/census.Q8_HEADER).read_text()))
            # This full translation unit instantiates all MMVQ formats, not only Q8.
            owner.compile([*flags, '-I'+str(original.parent)], cu, candidate, timeout=600)
            for file in files:
                file.chmod(0o400)
        image, selected = sm86.inspect(owner, candidate if arm == 'candidate' else installed, symbols, arm)
        need(arm == 'candidate' or image == checked['image'], 'installed Q8 image differs from census')
        images[arm] = image
        with selected.open() as stream:
            instructions[arm] = sections(stream, image['kernels'])
        files.append(selected)
    result = assess(shapes, images, instructions)
    owner.seal(files, images=images, census_sha256=CENSUS, assessment=result)
    return dict(result, build_sha256=down._digest(owner.stage/'build.json'), census_sha256=CENSUS,
                images={k: v['image'] for k, v in images.items()}, timed=False, deployment=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('census', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(study(args.run, args.census), sort_keys=True, allow_nan=False))
