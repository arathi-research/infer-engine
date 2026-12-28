"""Offline SM86 study of rolling only the cooperative T6 activation copy."""
import argparse
import json
import os
from pathlib import Path
import shutil

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_native_build import Build
import deep256_packed_census as census
from deep256_panel import Invalid, need
import deep256_q8_stage as stage
import deep256_sm86 as sm86
import deep256_stage_study as staging
import deep256_bounds_study as bounds

TRACK = 'q8-copy-loop'
BOUNDS = 'c007c13e46220a7585338b53f70b6c28e7f420a0845488767aa235d63ae03ca6'
_LOOP = '        for (int b = int(threadIdx.x) / 8; b < NCOLS * nb; b += THREADS / 8) {'
_MATH_OPS = ('IDP.4A.S8.S8', 'FMUL.FTZ', 'FFMA.FTZ', 'FADD.FTZ', 'SHFL.BFLY', 'LDS', 'LDS.128', 'STG.E')
_ENTRY = bounds._PACKED_ENTRY


def overlay(stock, cooperative):
    need(cooperative == stage.overlay(stock) and cooperative.count(_LOOP) == 1,
         'unexpected cooperative staging source')
    return cooperative.replace(_LOOP, '#pragma unroll 1\n' + _LOOP, 1)


def prior_bounds(owner, run, checked, old):
    guard.private(run, owner.stage.parent.parent, 68)
    folder = run / 'q8-bounds'
    guard.owned(folder, mode=0o700, directory=True)
    path = folder / 'build.json'
    guard.owned(path, mode=0o400)
    need(owner.bind(path) == BOUNDS, 'unapproved bounds build')
    manifest = down._json(path.read_bytes())
    down.verify_build(manifest)
    assessment = manifest['assessment']
    need(manifest['protocol'] == 1 and manifest['track'] == bounds.TRACK and
         manifest['engine_sha256'] == down.PINS['helpfix'] and
         manifest['census_sha256'] == staging.CENSUS and manifest['staging_sha256'] == bounds.STAGING and
         manifest['images']['before'] == manifest['images']['after'] == checked['image'] and
         manifest['images']['rejected'] == old['images']['candidate'] and
         assessment['eligible'] is False and any(assessment['rejections'].values()),
         'wrong or nonnegative bounds control')
    return folder, manifest


def launch_metadata(stream):
    """Capture every launch directive on all 24 SM86 packed entries."""
    expected = {f'q8sm606kernelILi{n}ELi{t}EE' for n in range(1, 9) for t in (8, 16, 32)}
    seen, key, directives, params, sm86 = {}, None, None, False, False
    for line in stream:
        code = line.partition('//')[0].strip()
        if code.startswith('.target '):
            sm86 = code.split()[1].rstrip(',') == 'sm_86'
        elif sm86 and (entry := down._PTX_ENTRY.match(code)):
            need(key is None, 'incomplete packed launch entry')
            if match := _ENTRY.search(entry[1]):
                key = match[0]
                need(key in expected and key not in seen, 'unexpected packed launch entry')
                directives, params = [], True
        elif key is not None:
            if code.startswith(')'):
                params = False
            elif code.startswith('{'):
                need(not params, 'incomplete packed parameters')
                seen[key] = directives
                key = None
            elif not params and code.startswith('.'):
                directives.append(' '.join(code.split()))
    need(key is None and seen.keys() == expected, 'missing packed launch entries')
    for directives in seen.values():
        need(len(directives) == 1 and bounds._MAX_THREADS.fullmatch(directives[0]) is not None and
             tuple(int(v or '1') for v in bounds._MAX_THREADS.fullmatch(directives[0]).groups()) == (256, 1, 1),
             'changed packed launch constraints')
    return seen


def assess(shapes, images, sections):
    widths = sorted({row['k'] for row in shapes if row['format'] == 'Q8_0'})
    need(tuple(widths) == bounds.WIDTHS, 'different packed T6 widths')
    symbols = census.fragments(shapes)
    need(images['before'] == images['after'] and sections['before'] == sections['after'], 'changed stock control')
    need(images['before']['image'] != images['staging']['image'] and
         images['bounds']['image'] not in (images['before']['image'], images['staging']['image']),
         'invalid historical controls')
    report, failures = {}, {role: [] for role in symbols}
    for arm in ('before', 'staging', 'bounds', 'candidate', 'after'):
        rows = images[arm]['kernels']
        need(rows.keys() == symbols.keys(), 'incomplete T6 lane coverage')
        report[arm] = {}
        for role, row in rows.items():
            symbol = bounds._bounded(symbols[role]) if arm == 'bounds' else symbols[role]
            need(symbol in row['symbol'], 'wrong T6 kernel inspected')
            parts = sections[arm].get(role)
            metrics = report[arm][role] = bounds._metrics(row, parts)
            issues = []
            if any(row[key] for key in ('STACK', 'LOCAL', 'LDL', 'STL')):
                issues.append('stack or local traffic')
            if row['SHARED'] or row['IMMA']:
                issues.append('unexpected static shared storage or matrix instructions')
            if parts is None:
                issues.append('missing or ambiguous staging barrier')
            else:
                try:
                    sites = staging.lowering(parts, arm not in ('before', 'after'), int(role[3:]))
                except Invalid as error:
                    issues.append(str(error))
                else:
                    metrics['lowering'] = sites
                    if row['signed_dp4a'] != row['dp4a'] or row['dp4a'] != sites['signed_dp4a'] or row['chains'] != {'4': sites['contracted_adds']}:
                        issues.append('changed signed DP4A chains')
                    if arm == 'candidate' and sites['scale_conversions'] != 1:
                        issues.append('copy loop has more than one static body')
                if arm == 'candidate' and any(parts[1][op] != sections['before'][role][1][op] for op in _MATH_OPS):
                    issues.append('changed compute instruction sites')
            if arm == 'candidate':
                if row['REG'] > bounds.REGISTER_LIMIT:
                    issues.append('register limit exceeded')
                failures[role].extend(issues)
            elif arm != 'bounds':
                need(not issues, 'unsupported stock or staging control')
    if images['candidate']['image'] in (images['before']['image'], images['staging']['image'], images['bounds']['image']):
        for issues in failures.values():
            issues.append('unchanged or previously rejected image')
    models = []
    for k in widths:
        role, = census.fragments([dict(k=k, format='Q8_0')])
        model = stage.model(k)
        a, b = model['stock'], model['candidate']
        need(all(y < x for x, y in zip(a['global_sectors'], b['global_sectors'], strict=True)) and
             b['shared_rounds']['4'] < a['shared_rounds']['16'], 'invalid traffic model')
        shared = model['proof']['activation_bytes'] + model['proof']['scale_bytes']
        cta = {arm: staging.resources(rows[role]['registers'], shared) for arm, rows in report.items()}
        need(cta['before'] == {512: 5, 2048: 5, 4096: 3}[k], 'unexpected stock residency control')
        if cta['candidate'] < cta['before']:
            failures[role].append(f'lower CTA residency bound at K={k}')
        model.update(dynamic_shared=shared, cta_bound=cta, lanes_per_row=int(role[3:]),
                     traffic_lowering_verified='lowering' in report['candidate'][role] and
                     report['candidate'][role]['lowering']['scale_conversions'] == 1,
                     bank_rounds=dict(stock=a['shared_rounds']['16'], cooperative=b['shared_rounds']['4']))
        models.append(model)
    def delta(candidate, baseline):
        # A spilling historical arm may not have a recognizable barrier.
        if 'memory_by_phase' not in baseline and 'memory_by_phase' in candidate:
            candidate = {key: value for key, value in candidate.items() if key != 'memory_by_phase'}
        return bounds._delta(candidate, baseline)

    deltas = {role: {arm: delta(report['candidate'][role], report[arm][role])
                     for arm in ('before', 'staging', 'bounds')} for role in symbols}
    return dict(eligible=not any(failures.values()), rejections=failures, kernels=report, deltas=deltas,
                models=models, register_limit=bounds.REGISTER_LIMIT, timed=False, deployment=False)


def study(run, source, rejected, rejected_bounds):
    owner = Build(run, TRACK, 74)
    checked = staging.prior(owner, source)
    folder, old = bounds.prior_stage(owner, rejected, checked)
    bound_folder, old_bounds = prior_bounds(owner, rejected_bounds, checked, old)
    shapes = checked['layout']['shapes']
    symbols = census.fragments(shapes)
    sm86.origin(owner)
    for module in (__file__, stage.__file__, staging.__file__, bounds.__file__, sm86.__file__):
        owner.bind(Path(module).resolve())
    installed, flags = census.installed(owner)
    original = owner.engine / census.SOURCE
    stock_header = owner.engine / census.Q8_HEADER
    cu, header, candidate = owner.stage / original.name, owner.stage / stock_header.name, owner.stage / installed.name
    old_header = bounds._frozen(owner, old, folder / header.name)
    old_sass = bounds._frozen(owner, old, folder / 'candidate/selected.sass')
    bound_sass = bounds._frozen(owner, old_bounds, bound_folder / 'candidate/selected.sass')
    images = {'staging': old['images']['candidate'], 'bounds': old_bounds['images']['candidate']}
    sections = {'staging': bounds._sections(old_sass, images['staging']['kernels']),
                'bounds': bounds._sections(bound_sass, images['bounds']['kernels'], candidate=True)}
    files, metadata = [], {}
    for arm in ('before', 'candidate', 'after'):
        if arm == 'candidate':
            shutil.copyfile(original, cu)
            header.write_text(overlay(stock_header.read_text(), old_header.read_text()))
            owner.compile([*flags, '-I'+str(original.parent)], cu, candidate, timeout=600)
            for path in (cu, header, candidate):
                path.chmod(0o400)
                files.append(path)
        obj = candidate if arm == 'candidate' else installed
        image, selected = sm86.inspect(owner, obj, symbols, arm)
        need(arm == 'candidate' or image == checked['image'], 'installed Q8 image differs from census')
        images[arm] = image
        sections[arm] = bounds._sections(selected, image['kernels'], candidate=arm == 'candidate')
        files.append(selected)
        ptx = owner.stage / (arm + '-launches.ptx')
        owner.call([down._tool('cuobjdump'), '-ptx', '-arch', 'sm_86', obj], output=ptx)
        try:
            with ptx.open() as stream:
                metadata[arm] = launch_metadata(stream)
        except Invalid as error:
            if arm != 'candidate':
                raise
            metadata[arm] = {'rejection': str(error)}
        finally:
            ptx.unlink()
    need(metadata['before'] == metadata['after'], 'changed stock launch metadata')
    result = assess(shapes, images, sections)
    if metadata['candidate'] != metadata['before']:
        result['eligible'] = False
        result['launch_rejection'] = metadata['candidate'].get('rejection', 'changed packed launch constraints')
    result['launch_metadata'] = metadata
    parents = dict(census_sha256=staging.CENSUS, staging_sha256=bounds.STAGING, bounds_sha256=BOUNDS)
    owner.seal(files, images=images, assessment=result, **parents)
    return dict(result, build_sha256=down._digest(owner.stage / 'build.json'), **parents,
                images={arm: image['image'] for arm, image in images.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('census', type=Path)
    parser.add_argument('staging', type=Path)
    parser.add_argument('bounds', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(study(args.run, args.census, args.staging, args.bounds), sort_keys=True, allow_nan=False))
