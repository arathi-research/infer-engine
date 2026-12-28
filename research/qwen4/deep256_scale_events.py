"""Replay the split-K16 graphs and validate complete T6 rotations."""
import hashlib
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_matrix_score as matrix
from deep256_panel import need
import deep256_scale_study as scale

ISSUE = 84
TRACK = guard.SCALE
CONTROL = 'd0dc1bb8ecc96ae990c5d8233688086b58ec6239603922a0215ff196507fdb51'
PARITY = 'ff04139f3627c434ea1e8a4e81027bcb818345cf89281802ef3441e63923ffba'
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
        elapsed += intervals(shape, witness, copies, PAIRS)
    need(elapsed < 30_000, 'event sum exceeds transient lifetime')
    return shapes, elapsed


def intervals(shape, witness, copies, pairs):
    """Validate a full rotation, converting the private decoded samples to ms per interval."""
    samples = shape.get('samples') if type(shape) is dict else None
    n = witness['n']
    need(type(samples) is list and len(samples) == len(pairs)*down.TRIPLETS and
         down._exact(shape, dict(n=n, copies=copies, weights_bytes=n*64*34*copies,
                     checks=[witness]*(copies-1), samples=samples)), 'incomplete rotation or parity witness')
    elapsed = 0.0
    for index, sample in enumerate(samples):
        j, pos = divmod(index, len(pairs))
        pair = pairs[(j+pos) % len(pairs)]
        need(type(sample) is list and len(sample) == 6 and down._exact(sample[:3], [j, *pair]) and
             all(down._positive(x) and 1e-6 <= x < 30e6/down.LAUNCHES for x in sample[3:]),
             'invalid or reordered T6 timing interval')
        for k in (3, 4, 5):
            sample[k] = sample[k]*down.LAUNCHES/1000
        elapsed += sample[3]+sample[4]+sample[5]
    return elapsed


def contrasts(shape, pairs):
    groups = {pair: [] for pair in pairs}
    for j, a, b, left, trial, right in shape['samples']:
        groups[a, b].append([j, left, trial, right])
    return {b+'_vs_'+a: matrix.bracket(rows) for (a, b), rows in groups.items()}


def diagnostics(parity, raw, reference):
    """A stopped run can establish device correctness, never an interval or a winner."""
    shapes, _ = _validate(parity, raw, reference)
    return dict(parity=True, timing_admissible=False, shapes=[
        dict(n=s['n'], copies=s['copies'], triplets=len(s['samples']),
             graph_calls=3*down.LAUNCHES*len(s['samples'])) for s in shapes])


def score(parity, raw, reference):
    shapes, elapsed = _validate(parity, raw, reference)
    results = {str(shape['n']): contrasts(shape, PAIRS) for shape in shapes}
    passed = {key: v['faster'] and results['8192'][key]['noninferior'] for key, v in results['512'].items()}
    selected = 'split' if passed['split_vs_stock'] else 'stock'
    if passed['aligned_vs_stock'] and (selected == 'stock' or passed['aligned_vs_split']):
        selected = 'aligned'
    return dict(comparisons=results, passed=passed, selection=selected, parity=True, timed=True,
                event_seconds=elapsed/1000, parity_sha256=hashlib.sha256(parity).hexdigest(),
                events_sha256=hashlib.sha256(raw).hexdigest(), serving=False, deployment=False)
