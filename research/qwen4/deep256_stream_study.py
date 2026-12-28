"""Build the one-node Q8 alternatives without opening a CUDA context."""
from collections import Counter
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_matrix_score as matrix
from deep256_native_build import Build
import deep256_packed_census as census
from deep256_panel import HERE, need
import deep256_scale_events as scale
import deep256_scale_study as baseline
import deep256_sm86 as sm86
import deep256_stage_study as staging

ISSUE = 87
TRACK = guard.STREAM
PIN = HERE/'deep256_q8_stream.sha256'
KERNEL = HERE/'deep256_q8_stream.cu'
OVERLAY = HERE/'deep256_stream_probe.patch'
SYMBOLS = {'cta128': 'deep256_q8_cta128', 'cta256': 'deep256_q8_cta256'}
DRIVER = 'b335e603f5caafbea9754186cb32dfd80981e8ba28e5a25dac2890251646cbe1'


def lowering(image, lines):
    """Check actual SM86 instructions, not source directives or occupancy claims."""
    counts = {}
    ops = None
    for line in lines:
        name = down._section(line)
        if name is not None:
            ops = None
            if name in SYMBOLS.values():
                need(name not in counts, 'duplicate streaming image')
                ops = counts[name] = Counter()
        elif ops is not None and (match := down._SITE.match(line)):
            op = match[2]
            if op.startswith('SHFL'):
                offset, mask = line.partition(';')[0].rsplit(',', 2)[-2:]
                need(op == 'SHFL.BFLY' and mask.strip() == '0x1f' and offset.strip().startswith('0x'),
                     'unexpected reduction or divergent shuffle fallback')
                ops['xor'+str(int(offset, 0))] += 1
            ops[op.partition('.')[0]] += 1
    kernels = image['kernels']
    need(kernels.keys() == SYMBOLS.keys() and set(counts) == set(SYMBOLS.values()), 'missing stream symbol')
    result = {}
    for key, symbol in SYMBOLS.items():
        row, code = kernels[key], counts[symbol]
        # The K loop has four iterations and is deliberately rolled. A lane
        # consumes one int4 per pass and performs six four-dot chains.
        need(row['symbol'] == symbol and not any(row[k] for k in ('STACK', 'LOCAL', 'SHARED', 'LDL', 'STL', 'IMMA'))
             and row['dp4a'] == row['signed_dp4a'] == 24 and row['chains'] == {'4': 6}
             and code['LDGSTS'] == (24 if key == 'cta128' else 12) and code['LDGDEPBAR'] == 3
             and code['DEPBAR'] and code['BAR'] == 1 and code['SHFL'] == code['FADD'] == 30
             and all(code['xor'+str(offset)] == 6 for offset in (16, 8, 4, 2, 1))
             and code['STG'] == code['FFMA'] == 6 and not (code['ATOM'] or code['RED'] or code['CALL']),
             'unapproved single-kernel staging, arithmetic or local traffic: '+key)
        result[key] = dict(registers=row['REG'], async_words=code['LDGSTS'], commits=code['LDGDEPBAR'],
                           signed_dp4a=row['signed_dp4a'], shuffles=code['SHFL'], sites=row['sites'])
    return result


def build(run, reference, inventory):
    owner = Build(run, TRACK, ISSUE)
    stage = owner.stage
    guard.private(reference, run.parent, 75)
    ref_path = reference/baseline.TRACK/'build.json'
    ref = scale._reference(ref_path)
    down.verify_build(ref)
    catalog = staging.prior(owner, inventory)
    sizes = {r['n']: r['count'] for r in catalog['layout']['shapes'] if r['k'] == 2048 and r['format'] == 'Q8_0'}
    need(sizes == {512: 100, 8192: 10} and catalog['widths']['physical']['6'] == 818 and
         ref['result']['census_sha256'] == staging.CENSUS and owner.bind(ref_path) == scale.CONTROL and
         owner.nvcc == ref['installed_cuda_compile'], 'different physical workload or compiler')
    census.installed(owner)
    _, link = sm86.origin(owner)
    for module in (__file__, scale.__file__, sm86.__file__, staging.__file__, matrix.__file__, KERNEL):
        owner.bind(Path(module).resolve())
    for name in ('deep256_q8_split.hpp', 'deep256_q8_k16.hpp', 'deep256_scale_oracle.hpp'):
        record, = (v for k, v in ref['inputs'].items() if Path(k).name == name)
        need(owner.bind(HERE/name) == record['sha256'], 'different oracle input')
    driver = stage/'probe.cu'
    need(owner.bind(baseline.PROBE) == DRIVER, 'different reference probe')
    owner.patch(baseline.PROBE, OVERLAY, driver)
    driver.chmod(0o400)
    obj, main = stage/'stream.o', stage/'probe.o'
    owner.compile(owner.nvcc[:-4], KERNEL, obj)
    obj.chmod(0o400)
    image, sass = sm86.inspect(owner, obj, SYMBOLS, 'stream')
    with sass.open() as lines:
        sites = lowering(image, lines)
    owner.compile([*owner.nvcc[:-4], '-I'+str(HERE)], driver, main)
    main.chmod(0o400)
    link.insert(link.index(str(main))+1, str(obj))
    binary = sm86.link_probe(owner, link)
    stock = ref['result']['linked']['stock']
    resources = owner.call([down._tool('cuobjdump'), '--dump-resource-usage', '-arch', 'sm_86', binary])
    linked = sm86._resources(resources.decode(), dict(SYMBOLS, stock=stock['symbol']))
    need(stock == linked['stock'] and all(all(linked[k][field] == image['kernels'][k][field]
         for field in ('symbol', 'REG', 'STACK', 'LOCAL', 'SHARED')) for k in SYMBOLS), 'different linked image')
    owner.seal([obj, main, driver, sass, binary], reference=str(ref_path), image=image, linked=linked, sites=sites)
    return dict(build_sha256=down._digest(stage/'build.json'), probe_sha256=down._digest(binary),
                sites=sites, linked=linked, image_sha256=image['image'])


def manifests(run):
    stage = run/TRACK
    source, binary = stage/'build.json', stage/(TRACK+'-probe')
    guard.owned(stage, mode=0o700, directory=True)
    guard.owned(source, mode=0o400)
    guard.owned(binary, mode=0o500)
    m = down._json(source.read_bytes())
    ref = scale._reference(Path(m['reference']))
    sass = stage/'stream/selected.sass'
    guard.owned(sass, mode=0o400)
    with sass.open() as lines:
        sites = lowering(m['image'], lines)
    need(m['protocol'] == 1 and m['track'] == TRACK and m['engine_sha256'] == down.PINS['helpfix'] and
         m['installed_cuda_compile'] == ref['installed_cuda_compile'] and Path(m['reference']).parents[2] == run.parent
         and m['inputs'][m['reference']]['sha256'] == scale.CONTROL and m['sites'] == sites
         and m['outputs'][str(sass)]['sha256'] == down._digest(sass) and
         m['linked']['stock'] == ref['result']['linked']['stock'] and
         all(m['linked'][k]['symbol'] == v for k, v in SYMBOLS.items()) and
         m['outputs'][str(binary)]['sha256'] == PIN.read_text().strip() == down._digest(binary),
         'unapproved single-kernel binary or workload')
    return m, ref


def recipe(run, m, ref, unit_s):
    runtime = Path(m['installed_cuda_compile'][0]).parent.parent/'lib64'
    stage = run/TRACK
    binary = stage/(TRACK+'-probe')
    probes = {name: dict(down.device_spec(stage, runtime, [str(binary), '--'+name], matrix.LIMIT), text_rows=1)
              for name in scale.ORDER}
    return dict(profile='SOLO', order=scale.ORDER, minimum_s=len(probes)*unit_s+55, arm_s=unit_s,
                primary='cta128_vs_stock_rotating_512', serving=False, retries=0, properties=down.UNIT_PROPERTIES,
                probes=probes, warmups=down.WARMUPS, launches=down.LAUNCHES, triplets=down.TRIPLETS, seed=down.SEED,
                reference_sha256=scale.CONTROL, build_sha256=down._digest(stage/'build.json'),
                parity_sha256=m['outputs'][str(binary)]['sha256'], probe_sha256=m['outputs'][str(binary)]['sha256'])
