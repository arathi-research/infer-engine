"""Verify native graph contracts and score complete IQ4_XS dense calls by width."""
import math

import deep256_campaign_down as down
import deep256_dense_build as dense
import deep256_matrix_score as score
from deep256_panel import need

WIDTHS = (1, 4, 8, 9, 12, 16, 6)


def _graph(kernels, t, tc):
    chunks = [min(8, t-i) for i in range(0, t, 8)]
    def node(role, grid, block):
        return dict(symbol=kernels[role]['symbol'], grid=[grid, 1, 1], block=block, dynamic_shared_bytes=0)
    nodes = [node('quant', 8*n, [256, 1, 1]) for n in chunks]
    if tc:
        nodes.append(node('tc1' if t <= 8 else 'tc2', 64, [256, 1, 1]))
    else:
        for n in chunks:
            nodes.append(node('single' if n == 1 else f'b6_{n}', 256 if n == 1 else 512, [32, 4, 1]))
    return dict(linear=True, matches=True, node_count=len(nodes), nodes=nodes)


def _floating(row, width):
    n = 2*width*1024
    bits, zeros = row['bit_differences'], row['signed_zero_only']
    need(type(bits) is type(zeros) is int and 0 <= zeros <= bits <= n and row['cells'] == n and
         row['guards'] is row['reproducible'] is row['q8_exact'] is row['q8_fixture'] is True and
         row['default_differences'] == 0 and row['useful_columns'] == width and
         row['tile_columns'] == 8*((width+7)//8), 'invalid dense parity')
    expected = 'exact' if not bits else ('signed_zero_only' if zeros == bits else 'bounded_fp_difference')
    need(row['classification'] == expected, 'misclassified dense differences')
    for key in ('control_error', 'tc_error', 'tc_vs_control'):
        metric = row[key]
        need(metric['nonfinite'] == metric['out_of_bound'] == 0 and
             all(type(x) in (float, int) and 0 <= x < 1e40 and math.isfinite(x)
                 for x in (metric['max_abs'], metric['relative_rms'])) and
             (metric['max_abs'] == 0) == (metric['relative_rms'] == 0), 'invalid dense error')
    need((row['tc_vs_control']['max_abs'] == 0) == (bits == zeros), 'unexplained bit differences')


def diagnostics(raw, kernels):
    """Validate device arithmetic and launch geometry independently of timing eligibility."""
    dense.verify(kernels)
    row, metadata = score.frame(raw)
    need(row['schema'] == 1, 'unknown MMA evidence')
    if not row['parity']:
        return score.rejected(row, metadata), None
    shape = row['shape']
    size = 96*1024*8*136
    need(type(shape['l2_bytes']) is int and 0 < shape['l2_bytes'] < size and row['reason'] is None and
         down._exact(shape, dict(sm=86, type=23, k=2048, n=1024, b6=1, chunk_limit=8, seed=173,
                    weight_bytes=1024*8*136, activation_bytes_per_col=8192, q8_bytes_per_col=2304,
                    output_bytes_per_col=4096, parity_slots=2, slots=96, l2_bytes=shape['l2_bytes'],
                    rotating_weight_bytes=size, beyond_l2=True, warmups=32, calls=128, triplets=12,
                    timing_unit='ms_per_128_complete_calls', widths=list(WIDTHS))), 'wrong dense shape')
    need(down._exact(row['integer'], dict(cases=9, cells=1152, mma_symbol=kernels['mma']['symbol'],
         dp4a_symbol=kernels['control']['symbol'], mma_mismatches=0, dp4a_mismatches=0, guards=True,
         inputs_unchanged=True)), 'integer witness mismatch')
    names = [f't{t}' for t in WIDTHS]
    fp = row['floating']
    need(list(row['timings']) == list(row['dispatch']) == names and fp['inputs_unchanged'] is True and
         fp.keys() == {'inputs_unchanged', *names}, 'missing width or changed fixture')
    for t, key in zip(WIDTHS, names, strict=True):
        a, b = _graph(kernels, t, False), _graph(kernels, t, True)
        need(down._exact(row['dispatch'][key], dict(control=a, tc=b, default=b if t >= 9 else a)),
             'wrong dense router or padded grid')
        _floating(fp[key], t)
    result = dict(metadata, screen=False, parity=True, integer=row['integer'], shape=shape,
                  floating=fp, bitwise_equal=not any(fp[key]['bit_differences'] for key in names),
                  default_tc=sorted(t for t in WIDTHS if t >= 9))
    return result, row['timings']


def reduce(raw, kernels):
    result, samples = diagnostics(raw, kernels)
    if samples is None:
        return result
    times = {key: score.bracket(rows, width_index=i) for i, (key, rows) in enumerate(samples.items())}
    return dict(result, timed=True, times=times,
                faster_widths=[t for t in sorted(WIDTHS) if times[f't{t}']['faster']])
