"""Validate complete single-node comparisons, never infer DRAM counters from timings."""
import hashlib

import deep256_bandwidth as bandwidth
import deep256_campaign_down as down
import deep256_matrix_score as matrix
from deep256_panel import need
import deep256_scale_events as scale

THREADS = {'stock': 256, 'cta128': 128, 'cta256': 256}
PAIRS = (('stock', 'cta128'), ('stock', 'cta256'), ('cta256', 'cta128'))
CASES = (('rotating_512', 512, 8), ('large_8192', 8192, 1), ('resident_512', 512, 1))


def device_proof(raw, reference):
    report, _ = matrix.frame(raw)
    frames = report.get('shapes')
    need(type(frames) is list and len(frames) == 2 and down._exact(report, dict(schema=1, k=2048, t=6,
         poisons=[90, 165], parity=True, reason=None, device=dict(major=8, minor=6, sm_count=82), shapes=frames)),
         'unverified single-kernel parity')
    for frame, expected, n in zip(frames, reference['host']['shapes'], (512, 8192), strict=True):
        dispatch = {}
        for name, threads in THREADS.items():
            grid = min(n // (threads//32), 492)
            node = dict(symbol=reference['linked'][name]['symbol'], grid=[grid, 1, 1], block=[threads, 1, 1],
                        dynamic_shared_bytes=13824)
            dispatch[name] = dict(linear=True, matches=True, node_count=1, nodes=[node])
        zero = dict(output_mismatches=0, stock_mismatches=0, guard_failures=0, input_failures=0)
        need(expected['n'] == n and down._exact(frame, dict(n=n, output_cells=n*6, repeats=2,
             input_digest=expected['input_digest'], output_digest=expected['output_digest'],
             dispatch=dispatch, arms=dict.fromkeys(THREADS, zero))), 'different dispatch, inputs, output or guard')
    return report


def score(parity, raw, reference):
    proof = device_proof(parity, reference)
    need(type(raw) is bytes and 0 < len(raw) <= matrix.LIMIT and raw.endswith(b'\n') and raw.count(b'\n') == 1,
         'invalid single-kernel event frame')
    frame = down._json(raw)
    need(type(frame) is dict and frame.keys() == {'parity', 'timing', 'bandwidth'} and
         down._exact(frame['parity'], proof), 'parity changed before timing')
    transfer = bandwidth.score(frame)
    timing = frame['timing']
    shapes = timing.get('shapes') if type(timing) is dict else None
    need(type(shapes) is list and len(shapes) == len(CASES) and down._exact(timing, dict(shapes=shapes,
         warmups=down.WARMUPS, launches=down.LAUNCHES, triplets=down.TRIPLETS)), 'incomplete timing schedule')
    elapsed = 0.0
    for shape, (_, n, copies) in zip(shapes, CASES, strict=True):
        witness = proof['shapes'][int(n == 8192)]
        elapsed += scale.intervals(shape, witness, copies, PAIRS)
    transfer_ms = sum(sum(arm['samples']) for arm in frame['bandwidth'].values())
    need(elapsed + transfer_ms < 30_000, 'event sums exceed transient lifetime')
    comparisons, rates = {}, {}
    for shape, (case, n, _) in zip(shapes, CASES, strict=True):
        row = comparisons[case] = scale.contrasts(shape, PAIRS)
        # Pair each candidate with its own stock controls. The repeated
        # resident case is explanatory only: never rank on its timings.
        rates[case] = {}
        for name in ('cta128', 'cta256'):
            a, b, c = row[name+'_vs_stock']['median_us']
            rates[case][name] = dict(stock=bandwidth.projection(n, min(a, c)), candidate=bandwidth.projection(n, b))
    passed = {key: item['faster'] and comparisons['large_8192'][key]['noninferior']
              for key, item in comparisons['rotating_512'].items()}
    selection = 'cta256' if passed['cta256_vs_stock'] else 'stock'
    if passed['cta128_vs_stock'] and (selection == 'stock' or passed['cta128_vs_cta256']):
        selection = 'cta128'
    return dict(parity=True, timed=True, selection=selection, comparisons=comparisons, passed=passed,
                projections=rates, bandwidth=transfer, event_seconds=elapsed/1000, transfer_seconds=transfer_ms/1000,
                parity_sha256=hashlib.sha256(parity).hexdigest(), events_sha256=hashlib.sha256(raw).hexdigest(),
                serving=False, deployment=False)
