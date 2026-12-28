"""Build and score the T6 whole-graph comparison. Never load a CUDA context here."""
import hashlib
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_matrix_score as matrix
from deep256_native_build import Build
from deep256_panel import need
import deep256_scale_provenance as provenance
import deep256_scale_study as scale
import deep256_sm86 as sm86

ISSUE = 84
TRACK = guard.SCALE
CONTROL = 'd0dc1bb8ecc96ae990c5d8233688086b58ec6239603922a0215ff196507fdb51'
PARITY = 'ff04139f3627c434ea1e8a4e81027bcb818345cf89281802ef3441e63923ffba'
EVENT_BUILD = '1a31b8752b75ce255c782d50ae802c1890e216222e8fcc2dd0ae79a6b8af02e4'
PIN = Path(__file__).with_name('deep256_scale_bench.sha256')
PAIRS = (('stock', 'split'), ('stock', 'aligned'), ('split', 'aligned'))
ORDER = ['parity', 'events']


def _reference(path):
    guard.private(path.parent.parent, path.parent.parent.parent, 75)
    guard.owned(path, mode=0o400)
    raw = path.read_bytes()
    need(path.parent.name == scale.TRACK and path.name == 'build.json' and
         hashlib.sha256(raw).hexdigest() == CONTROL, 'different #75 build')
    ref = down._json(raw)
    result = ref['result']
    binary = path.parent/'q8-scale-probe'
    guard.owned(binary, mode=0o500)
    need(result['eligible'] is True and result['split_sha256'] == scale.SPLIT and
         result['probe_sha256'] == ref['outputs'][str(binary)]['sha256'] == PARITY,
         'unapproved parity executable')
    return ref


def _event_object(owner):
    # A new nvcc compilation need not reproduce the original driver object.
    # Link the reviewed one directly; it is an input, not a new output.
    _, run = provenance.original(owner.stage.parent.parent)
    path, probe = run/TRACK/'build.json', run/TRACK/'probe.o'
    guard.owned(path, mode=0o400)
    guard.owned(probe, mode=0o400)
    need(owner.bind(path) == EVENT_BUILD, 'different event build')
    manifest = down._json(path.read_bytes())
    source, = (v for k, v in manifest['inputs'].items() if Path(k).name == scale.PROBE.name)
    need(owner.bind(scale.PROBE) == source['sha256'] and
         owner.bind(probe) == manifest['outputs'][str(probe)]['sha256'] and
         owner.nvcc == manifest['installed_cuda_compile'], 'different event driver or toolchain')
    return probe


def build(run, reference):
    owner = Build(run, TRACK, ISSUE)
    guard.private(reference, run.parent, 75)
    path = reference/scale.TRACK/'build.json'
    ref = _reference(path)
    down.verify_build(ref)
    control, = (Path(p) for p in ref['inputs'] if Path(p).name == 'split.o')
    aligned = path.parent/'aligned.o'
    old = path.parent/'q8-scale-probe'
    need(owner.bind(path) == CONTROL and owner.bind(old) == PARITY and
         owner.bind(control) == ref['inputs'][str(control)]['sha256'] and
         owner.bind(aligned) == ref['outputs'][str(aligned)]['sha256'] and
         owner.nvcc == ref['installed_cuda_compile'], 'different reference objects or compiler')
    for module in (__file__, scale.__file__, sm86.__file__, matrix.__file__, scale.PROBE):
        owner.bind(Path(module).resolve())
    _, link = sm86.origin(owner)
    expected = ref['result']['linked']
    probe = _event_object(owner)
    binary, linked = scale._link(owner, link, probe, control, aligned, expected)
    digest = down._digest(binary)
    need(linked == expected and digest == PIN.read_text().strip(), 'unapproved T6 event executable')
    for key in ('deep256_q8_split.hpp', 'deep256_q8_k16.hpp', 'deep256_scale_oracle.hpp'):
        previous, = (info for p, info in ref['inputs'].items() if Path(p).name == key)
        need(owner.bind(scale.HERE/key) == previous['sha256'], 'reference header drift')
    owner.seal([binary], reference=str(path), linked=linked)
    return dict(build_sha256=down._digest(owner.stage/'build.json'), probe_sha256=digest,
                parity_sha256=PARITY, linked=linked)


def manifests(run):
    stage = run/TRACK
    guard.owned(stage, mode=0o700, directory=True)
    path, binary = stage/'build.json', stage/(TRACK+'-probe')
    guard.owned(path, mode=0o400)
    guard.owned(binary, mode=0o500)
    m = down._json(path.read_bytes())
    ref = _reference(Path(m['reference']))
    need(Path(m['reference']).parents[2] == run.parent and m['protocol'] == 1 and m['track'] == TRACK and
         m['inputs'][m['reference']]['sha256'] == CONTROL and m['engine_sha256'] == down.PINS['helpfix'] and
         m['installed_cuda_compile'] == ref['installed_cuda_compile'] and m['linked'] == ref['result']['linked'] and
         m['outputs'][str(binary)]['sha256'] == PIN.read_text().strip() == down._digest(binary),
         'unapproved T6 timing build')
    return m, ref


def recipe(run, m, ref, unit_s):
    runtime = Path(m['installed_cuda_compile'][0]).parent.parent/'lib64'
    stage = run/TRACK
    base = Path(m['reference']).parent
    parity = down.device_spec(base, runtime, [str(base/'q8-scale-probe'), '--parity'], matrix.LIMIT)
    need(parity == ref['parity_probe'], 'unbound parity recipe')
    binary = stage/(TRACK+'-probe')
    events = down.device_spec(stage, runtime, [str(binary), '--events'], matrix.LIMIT)
    return dict(profile='SOLO', order=ORDER, minimum_s=len(ORDER)*unit_s+55, arm_s=unit_s,
                primary='aligned_vs_stock_n512', serving=False, retries=0, properties=down.UNIT_PROPERTIES,
                probes=dict(parity=dict(parity, text_rows=1), events=dict(events, text_rows=1)),
                warmups=down.WARMUPS, launches=down.LAUNCHES, triplets=down.TRIPLETS, seed=down.SEED,
                reference_sha256=CONTROL, parity_sha256=PARITY, build_sha256=down._digest(stage/'build.json'),
                probe_sha256=m['outputs'][str(binary)]['sha256'])


def _validate(parity, raw, reference):
    """Validate both frames and the full schedule without ranking the arms."""
    proof = scale.device_proof(parity, reference)
    need(0 < len(raw) <= matrix.LIMIT and raw.endswith(b'\n') and raw.count(b'\n') == 1, 'invalid event frame')
    row = down._json(raw)
    t = row.get('timing') if type(row) is dict else None
    need(type(t) is dict and down._exact(row, dict(parity=proof, timing=t)), 'event parity rejected or changed')
    shapes = t.get('shapes')
    need(type(shapes) is list and len(shapes) == 2 and down._exact(t, dict(shapes=shapes, warmups=down.WARMUPS,
         launches=down.LAUNCHES, triplets=down.TRIPLETS)), 'incomplete timing schedule')
    elapsed = 0.0
    for shape, witness, copies in zip(shapes, proof['shapes'], (8, 1), strict=True):
        n = witness['n']
        samples = shape.get('samples') if type(shape) is dict else None
        need(type(samples) is list and len(samples) == len(PAIRS)*down.TRIPLETS and
             down._exact(shape, dict(n=n, copies=copies, weights_bytes=n*64*34*copies,
                         checks=[witness]*(copies-1), samples=samples)), 'incomplete rotation or parity witness')
        for index, sample in enumerate(samples):
            j, pos = divmod(index, len(PAIRS))
            pair = PAIRS[(j+pos) % len(PAIRS)]
            need(type(sample) is list and len(sample) == 6 and down._exact(sample[:3], [j, *pair]) and
                 all(down._positive(x) and 1e-6 <= x < 30e6/down.LAUNCHES for x in sample[3:]),
                 'invalid or reordered T6 timing interval')
            # This private decoded frame uses milliseconds per interval from here on.
            for k in (3, 4, 5):
                sample[k] = sample[k]*down.LAUNCHES/1000
            elapsed += sample[3]+sample[4]+sample[5]
        need(elapsed < 30_000, 'event sum exceeds transient lifetime')
    return shapes, elapsed


def diagnostics(parity, raw, reference):
    """A stopped run can establish device correctness, never an interval or a winner."""
    shapes, _ = _validate(parity, raw, reference)
    return dict(parity=True, timing_admissible=False, shapes=[
        dict(n=s['n'], copies=s['copies'], triplets=len(s['samples']),
             graph_calls=3*down.LAUNCHES*len(s['samples'])) for s in shapes])


def score(parity, raw, reference):
    shapes, elapsed = _validate(parity, raw, reference)
    results = {}
    for shape in shapes:
        groups = {pair: [] for pair in PAIRS}
        for j, a, b, left, trial, right in shape['samples']:
            groups[a, b].append([j, left, trial, right])
        results[str(shape['n'])] = {b+'_vs_'+a: matrix.bracket(rows) for (a, b), rows in groups.items()}
    passed = {key: v['faster'] and results['8192'][key]['noninferior'] for key, v in results['512'].items()}
    selected = 'split' if passed['split_vs_stock'] else 'stock'
    if passed['aligned_vs_stock'] and (selected == 'stock' or passed['aligned_vs_split']):
        selected = 'aligned'
    return dict(comparisons=results, passed=passed, selection=selected, parity=True, timed=True,
                event_seconds=elapsed/1000, parity_sha256=hashlib.sha256(parity).hexdigest(),
                events_sha256=hashlib.sha256(raw).hexdigest(), serving=False, deployment=False)
