"""Compile and inspect one private SM86 T6 launch-bounds challenger; never run it."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_native_build import Build
import deep256_packed_census as census
from deep256_panel import Invalid, need
import deep256_q8_stage as stage
import deep256_sm86 as sm86
import deep256_stage_study as staging

TRACK = 'q8-bounds'
STAGING = '69a719ee6f22ac2f0975ef4a8cf16118ed5a3fff2bae5d2287c935ec0701052f'
WIDTHS = (512, 2048, 4096)
REGISTER_LIMIT = 48
_KERNEL = 'template<int NCOLS, int TPR>\n__launch_bounds__(THREADS)\n__global__ void kernel('
_BOUNDED_KERNEL = 'template<int NCOLS, int TPR>\n__launch_bounds__(THREADS, 5)\n__global__ void kernel_bounds('
_WRAPPERS = 'template<int NCOLS, int TPR>\ninline bool configure_smem('
_DISPATCH = 'case 6: return launch_cols<6>(qs, d, x, y, n_in, n_out, s);'
_NAMES = re.compile(r'\b(kernel|configure_smem|launch_one|launch_cols)(?=[<(])')
_PACKED_ENTRY = re.compile(r'q8sm60(?:6kernel|13kernel_bounds)ILi\d+ELi\d+EE')
_MAX_THREADS = re.compile(r'\.maxntid\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?')
_MIN_BLOCKS = re.compile(r'\.minnctapersm\s+(\d+)')
_MATH = ('signed_dp4a', 'contracted_adds', 'xor_shuffles', 'outputs')


def _block(source, start, end):
    need(source.count(start) == source.count(end) == 1, 'unexpected Q8 sibling context')
    block, stop, _ = source.partition(start)[2].partition(end)
    need(stop and block.endswith('}\n\n'), 'incomplete Q8 sibling context')
    return start + block


def overlay(stock, cooperative):
    """Keep the stock kernels/wrappers, rerouting just case 6 to a bounded sibling."""
    need(cooperative == stage.overlay(stock), 'different cooperative staging source')
    stop = '// One workgroup per SM '
    kernel = _block(cooperative, _KERNEL, stop)
    kernel = kernel.replace(_KERNEL, _BOUNDED_KERNEL, 1)
    signature_end = 'float* __restrict__ y, int n_in, int n_out) {\n'
    need(kernel.count(signature_end) == 1, 'unexpected bounded kernel signature')
    kernel = kernel.replace(signature_end, signature_end + '    static_assert(NCOLS == 6);\n', 1)
    wrapper_stop = '// false: a shape this kernel does not take '
    wrappers = _block(stock, _WRAPPERS, wrapper_stop)
    need(Counter(_NAMES.findall(wrappers)) == {'kernel': 3, 'configure_smem': 2, 'launch_one': 4, 'launch_cols': 1}
         and stock.count(_DISPATCH) == 1, 'unexpected Q8 launch or dispatch context')
    wrappers = _NAMES.sub(r'\1_bounds', wrappers)
    return (stock.replace(stop, kernel + stop, 1).replace(wrapper_stop, wrappers + wrapper_stop, 1)
            .replace(_DISPATCH, _DISPATCH.replace('launch_cols', 'launch_cols_bounds'), 1))


def _bounded(symbol):
    return symbol.replace('6kernel', '13kernel_bounds')


def launch_metadata(stream):
    """Check all 24 packed Q8 launch entries, including the unmeasured T6 TPR16."""
    expected = {}
    for ncols in range(1, 9):
        for lanes in (8, 16, 32):
            base = f'q8sm606kernelILi{ncols}ELi{lanes}EE'
            minimum = 5 if ncols == 6 else None
            expected[_bounded(base) if minimum else base] = ((256, 1, 1), minimum)
    seen, key, dims, blocks = {}, None, None, None
    sm86 = False
    for line in stream:
        code = line.partition('//')[0].strip()
        if code.startswith('.target '):
            sm86 = code.split()[1].rstrip(',') == 'sm_86'
        elif sm86 and (entry := down._PTX_ENTRY.match(code)):
            need(key is None, 'incomplete packed Q8 launch entry')
            if packed := _PACKED_ENTRY.search(entry[1]):
                key, dims, blocks = packed[0], None, None
                need(key in expected and key not in seen, 'unexpected packed Q8 launch entry')
        elif key is not None:
            if threads := _MAX_THREADS.fullmatch(code):
                need(dims is None, 'duplicate Q8 thread bound')
                dims = tuple(int(v or '1') for v in threads.groups())
            elif minimum := _MIN_BLOCKS.fullmatch(code):
                need(blocks is None, 'duplicate Q8 block bound')
                blocks = int(minimum[1])
            elif code.startswith('{'):
                seen[key] = (dims, blocks)
                key = None
    need(key is None and seen == expected, 'missing or incorrect T6-only launch bounds')
    return dict(bounded=3, stock=21)


def prior_stage(owner, run, checked):
    guard.private(run, owner.stage.parent.parent, 60)
    folder = run/'q8-stage'
    guard.owned(folder, mode=0o700, directory=True)
    path = folder/'build.json'
    guard.owned(path, mode=0o400)
    need(owner.bind(path) == STAGING, 'unapproved cooperative staging build')
    manifest = down._json(path.read_bytes())
    images = manifest['images']
    need(manifest['protocol'] == 1 and manifest['track'] == 'q8-stage' and
         manifest['engine_sha256'] == down.PINS['helpfix'] and manifest['census_sha256'] == staging.CENSUS and
         manifest['assessment']['eligible'] is False and images['before'] == images['after'] == checked['image'] and
         images['candidate']['image'] != checked['image']['image'], 'wrong rejected staging baseline')
    down.verify_build(manifest)
    return folder, manifest


def _frozen(owner, manifest, path):
    need(str(path) in manifest['outputs'] and owner.bind(path) == manifest['outputs'][str(path)]['sha256'],
         'changed cooperative build artifact')
    return path


def _sections(path, kernels, *, candidate=False):
    with path.open() as stream:
        try:
            return staging.sections(stream, kernels)
        except Invalid:
            if not candidate:
                raise
            # No traffic claim is allowed without a unique CTA barrier. Resource and
            # whole-kernel counters are still useful even when there are spills.
            return {}


def _metrics(row, parts):
    result = dict(registers=row['REG'], stack_bytes=row['STACK'], local_bytes=row['LOCAL'],
                  static_shared_bytes=row['SHARED'], instructions=row['sites'],
                  signed_dp4a=row['signed_dp4a'], chains=row['chains'],
                  memory_sites={k: row[k] for k in ('LDG', 'LDS', 'STS', 'LDL', 'STL')})
    if parts is not None:
        result['memory_by_phase'] = {
            name: {op: count for op, count in ops.items() if op.startswith(('LD', 'ST', 'CP'))}
            for name, ops in zip(('staging', 'compute'), parts, strict=True)}
    return result


def _delta(candidate, baseline):
    def diff(a, b):
        return {key: a.get(key, 0) - b.get(key, 0) for key in a.keys() | b.keys() if a.get(key, 0) != b.get(key, 0)}

    result = dict(instructions=candidate['instructions'] - baseline['instructions'],
                  memory_sites=diff(candidate['memory_sites'], baseline['memory_sites']))
    if 'memory_by_phase' in candidate:
        result['memory_by_phase'] = {name: diff(sites, baseline['memory_by_phase'][name])
                                     for name, sites in candidate['memory_by_phase'].items()}
    return result


def assess(shapes, images, sections):
    widths = sorted({row['k'] for row in shapes if row['format'] == 'Q8_0'})
    need(tuple(widths) == WIDTHS, 'different packed T6 widths')
    stock, prior, bounded = (images[arm]['image'] for arm in ('before', 'rejected', 'candidate'))
    need(images['before'] == images['after'] and sections['before'] == sections['after'] and
         len({stock, prior, bounded}) == 3, 'changed stock or missing private challenger')
    symbols = census.fragments(shapes)
    report, failures = {}, {}
    for arm in ('before', 'rejected', 'candidate'):
        rows = images[arm]['kernels']
        need(rows.keys() == symbols.keys(), 'incomplete T6 lane coverage')
        report[arm] = {}
        for role, row in rows.items():
            symbol = symbols[role]
            if arm == 'candidate':
                symbol = _bounded(symbol)
            need(symbol in row['symbol'], 'wrong T6 kernel inspected')
            parts = sections[arm].get(role)
            metrics = report[arm][role] = _metrics(row, parts)
            issues = []
            if any(row[key] for key in ('STACK', 'LOCAL', 'LDL', 'STL')):
                issues.append('stack or local traffic')
            if row['SHARED'] or row['IMMA']:
                issues.append('unexpected static shared storage or matrix instructions')
            if parts is None:
                issues.append('missing or ambiguous staging barrier')
            else:
                try:
                    sites = staging.lowering(parts, arm != 'before', int(role[3:]))
                except Invalid as error:
                    issues.append(str(error))
                else:
                    metrics['lowering'] = sites
                    if not (row['signed_dp4a'] == row['dp4a'] == sites['signed_dp4a'] and
                            row['chains'] == {'4': sites['contracted_adds']}):
                        issues.append('changed signed DP4A chains')
                    if arm != 'before' and any(sites[key] != report['before'][role]['lowering'][key] for key in _MATH):
                        issues.append('changed arithmetic, XOR or output sites')
            if arm == 'candidate':
                if row['REG'] > REGISTER_LIMIT:
                    issues.append('register limit exceeded')
                failures[role] = issues
            else:
                need(not issues, 'unsupported stock or rejected staging baseline')

    models = []
    for k in widths:
        role, = census.fragments([dict(k=k, format='Q8_0')])
        model = stage.model(k)
        a, b = model['stock'], model['candidate']
        # The stock verifier must show two STS.128 per record; do not compare
        # against a weaker scalar store assumption.
        need(all(y < x for x, y in zip(a['global_sectors'], b['global_sectors'], strict=True)) and
             b['shared_rounds']['4'] < a['shared_rounds']['16'], 'no strict staging gain')
        smem = model['proof']['activation_bytes'] + model['proof']['scale_bytes']
        bound = {arm: staging.resources(rows[role]['registers'], smem) for arm, rows in report.items()}
        if bound['candidate'] < bound['before']:
            failures[role].append(f'lower CTA residency bound at K={k}')
        # With unverified machine code this is still the model of the intended
        # source, not a sector or bank claim about the emitted kernel.
        model.update(dynamic_shared=smem, cta_bound=bound, lanes_per_row=int(role[3:]),
                     traffic_lowering_verified='lowering' in report['candidate'][role],
                     bank_rounds=dict(stock=a['shared_rounds']['16'], cooperative=b['shared_rounds']['4']))
        models.append(model)
    deltas = {role: {arm: _delta(report['candidate'][role], report[arm][role]) for arm in ('before', 'rejected')}
              for role in symbols}
    return dict(eligible=not any(failures.values()), rejections=failures, kernels=report, deltas=deltas,
                launch_bounds=[256, 5], register_limit=REGISTER_LIMIT, models=models, timed=False, deployment=False)


def study(run, source, rejected):
    owner = Build(run, TRACK, 68)
    checked = staging.prior(owner, source)
    folder, old = prior_stage(owner, rejected, checked)
    shapes = checked['layout']['shapes']
    symbols = census.fragments(shapes)
    sm86.origin(owner)
    for module in (__file__, stage.__file__, staging.__file__):
        owner.bind(Path(module).resolve())
    installed, flags = census.installed(owner)
    candidate = owner.stage/installed.name
    original = owner.engine/census.SOURCE
    stock_header = owner.engine/census.Q8_HEADER
    cu, header = owner.stage/original.name, owner.stage/stock_header.name
    old_header = _frozen(owner, old, folder/header.name)
    old_sass = _frozen(owner, old, folder/'candidate/selected.sass')
    images = {'rejected': old['images']['candidate']}
    sections = {'rejected': _sections(old_sass, images['rejected']['kernels'])}
    files = []
    for arm in ('before', 'candidate', 'after'):
        if arm == 'candidate':
            # Keep the TU intact. Its quoted include resolves to this private sibling header.
            shutil.copyfile(original, cu)
            header.write_text(overlay(stock_header.read_text(), old_header.read_text()))
            owner.compile([*flags, '-I'+str(original.parent)], cu, candidate, timeout=600)
            for file in (cu, header, candidate):
                file.chmod(0o400)
                files.append(file)
            fragments = {role: _bounded(symbol) for role, symbol in symbols.items()}
        else:
            fragments = symbols
        image, selected = sm86.inspect(owner, candidate if arm == 'candidate' else installed, fragments, arm)
        need(arm == 'candidate' or image == checked['image'], 'installed Q8 image differs from census')
        images[arm] = image
        sections[arm] = _sections(selected, image['kernels'], candidate=arm == 'candidate')
        files.append(selected)
    result = assess(shapes, images, sections)
    # Verify the compiler received the intended constraint and no other Q8
    # instance inherited it. PTX is inspected, not compiled or executed again.
    ptx = owner.stage/'launches.ptx'
    owner.call([down._tool('cuobjdump'), '-ptx', '-arch', 'sm_86', candidate], output=ptx)
    with ptx.open() as stream:
        try:
            result['launch_metadata'] = launch_metadata(stream)
        except Invalid as error:
            result.update(eligible=False, launch_metadata=dict(rejection=str(error)))
    ptx.unlink()
    parents = dict(census_sha256=staging.CENSUS, staging_sha256=STAGING)
    owner.seal(files, images=images, assessment=result, **parents)
    return dict(result, build_sha256=down._digest(owner.stage/'build.json'), **parents,
                images={arm: image['image'] for arm, image in images.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('census', type=Path)
    parser.add_argument('rejected_staging', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(study(args.run, args.census, args.rejected_staging), sort_keys=True, allow_nan=False))
