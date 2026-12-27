"""Score complete stream-local event brackets, not isolated instructions."""
import hashlib
import re

import deep256_campaign_down as down
import deep256_sm86 as sm86
from deep256_panel import need

LIMIT = 1 << 20
GPU_MIX = '9b9d2dcd127770d8ffcdad48134ce6e94ad3b2978b38a51281fc90dfbaf7adf8'
PROFILE = '9b5aea069f2da41183455dc8c4e72c7cb9e7467922cc60333248996c7d4d7815'


def expected_shapes():
    def shape(groups, entries, counts):
        return dict(unique_slots=96, gate_up_weight_bytes=96*2*down.GU_BYTES, groups=groups,
                    entries=entries, cap_counts_8_to_48=counts)
    # These are the sealed #51 sample, not rounded bin fractions of #37.
    mix = shape(2390+696+282+105+47+14, 2390+2*696+3*282+4*105+5*47+6*14, [4, 2, 2, 30, 0, 90])
    result = {'mix': mix}
    for t in range(1, 9):
        result[f't{t}'] = shape(3*128, 3*t*128, [128 if i == (3*t-1)//8 else 0 for i in range(6)])
    return result


def bracket(rows, *, width_index=None):
    need(type(rows) is list and len(rows) == 12, 'expected twelve triplets')
    values = []
    for i, row in enumerate(rows):
        if width_index is None:
            need(type(row) is list and len(row) == 4, 'wrong bracket')
            index, *ms = row
        else:
            need(type(row) is dict and row.keys() == {'index', 'slot_offset', 'ms'} and
                 type(row['slot_offset']) is int and row['slot_offset'] == (width_index*31+i*17) % 96,
                 'invalid rotating offset')
            index, ms = row['index'], row['ms']
        need(type(index) is int and index == i and type(ms) is list and len(ms) == 3 and
             all(down._positive(x) and x < 30000 for x in ms), 'incomplete or misordered CUDA interval')
        values.append(ms)
    mids, ratio, drift = down._ratios(values)
    low, high = down._paired_interval(values)
    return dict(median_us=[m*1000/128 for m in mids], ratio=ratio, paired_ci95=[low, high], drift=drift,
                wins=sum(b < min(a, c) for a, b, c in values),
                faster=ratio >= 1/.95 and ratio > drift and low > 1, noninferior=ratio >= 1/1.03)


def frame(raw):
    need(type(raw) is bytes and 0 < len(raw) <= LIMIT and raw.endswith(b'\n') and raw.count(b'\n') == 1,
         'invalid probe frame')
    row = down._json(raw)
    need(type(row) is dict and type(row.get('parity')) is bool, 'missing device verdict')
    return row, dict(payload_sha256=hashlib.sha256(raw).hexdigest(), deployment=False, serving=False)


def rejected(row, metadata):
    need(type(row.get('reason')) is str and re.fullmatch('[a-z0-9-]{1,128}', row['reason']) and
         row.get('timings') is None, 'inconsistent device rejection')
    return dict(metadata, parity=False, timed=False, screen=False, reason=row['reason'])


def fused(raw, kernels):
    sm86.fused_sites(kernels)
    row, metadata = frame(raw)
    if not row['parity']:
        need(row.keys() == {'parity', 'reason'}, 'unexpected rejected timing fields')
        return rejected(row, metadata)
    flags = dict(integer_cases=512, phase1=True, phase0=True, hidden_bytes_per_entry=576,
                 scattered_output=True, untouched_float_scratch=True, guards=True, immutable_inputs=True,
                 different_poisons=True, fused_to_down=True, grid_override_fallback=True, unequal_caps_fallback=True)
    expected = expected_shapes()
    need(row['schema'] == 1 and row['sm'] == 86 and row['seed'] == 173 and row['geometry'] == [23, 12, 2048, 512]
         and row['warmups'] == 32 and row['launches'] == 128 and row['triplets'] == 12 and
         row['checks'] == flags and all(type(v) is type(flags[k]) for k, v in row['checks'].items()) and
         row['symbols'] == {role: entry['symbol'] for role, entry in kernels.items()} and
         row['launch_geometry'] == dict(grid_x=[16, 32], block_x=256, shared_bytes=[9216, 2304]) and
         type(row['l2_bytes']) is int and 0 < row['l2_bytes'] < 96*2*down.GU_BYTES and
         row['cap_basis'] == 'inferred' and row['shapes'] == expected and list(row['timings']) == list(expected),
         'unmatched fused dispatch, cap or output')
    times = {key: bracket(rows) for key, rows in row['timings'].items()}
    secondary = [key for key, sample in times.items() if key != 'mix' and not sample['noninferior']]
    return dict(metadata, parity=True, timed=True, times=times, secondary_regressions=secondary,
                screen=times['mix']['faster'] and not secondary, shapes=expected, checks=flags,
                symbols=row['symbols'], launch_geometry=row['launch_geometry'], l2_bytes=row['l2_bytes'])
