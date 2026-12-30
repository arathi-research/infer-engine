"""Diagnose the same pick, not the cost or quality of different completions."""
import hashlib
import math
from pathlib import Path

import deep256_campaign_guard as guard
import deep256_static_residency as placement
import native_boundary as boundary
import native_first_oracle as first
import native_gdn_oracle as gdn
import native_inputs as native
import native_release_inputs as inputs
import native_session_oracle as session

_PROFILE = '2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c'
_COLD = range(0, inputs.NROWS, 2)
_WARM = range(1, inputs.NROWS, 2)


def _maps(plan):
    path = Path(plan['argv'][1]) / 'expert-profile-40x256.bin'
    data = path.read_bytes()
    if plan['inputs'][str(path)]['sha'] != _PROFILE or hashlib.sha256(data).hexdigest() != _PROFILE:
        raise ValueError('unrecognized ranked expert profile')
    ranks = placement.read_profile(data)
    maps = {}
    for side, slots in first._SLOTS.items():
        layers = [[] for _ in range(placement.LAYERS)]
        for pair in ranks[:slots]:
            layer, expert = divmod(pair, placement.EXPERTS)
            layers[layer].append(expert)
        maps[side] = layers
    return maps


def _window(sample, pos, width, residency):
    boundary._object(sample, ('pos', 'width', 'layers'))
    layers = sample['layers']
    if (not boundary._integer(sample['pos'], pos, pos) or not boundary._integer(sample['width'], width, width)
            or type(layers) is not list or len(layers) != placement.LAYERS or
            any(type(pair) is not list or len(pair) != 2 or not boundary._hex(pair[0], 16) or
                not boundary._hex(pair[1], width * 8 * 4) for pair in layers)):
        raise ValueError('invalid probe window')
    boundary._routes(''.join(pair[1] for pair in layers), width, residency)


def _top(top, winner):
    if (type(top) is not list or len(top) != 2 or
            any(type(pair) is not list or len(pair) != 2 or
                not boundary._integer(pair[0], 0, boundary._VOCAB - 1) or
                type(pair[1]) not in (int, float) or abs(pair[1]) > 3.4028234663852886e38 or
                not math.isfinite(pair[1]) for pair in top) or
            top[0][0] != winner or top[0][0] == top[1][0] or top[0][1] < top[1][1]):
        raise ValueError('invalid top-two witness')


def _probe(row, cut, residency):
    p = row['probe']
    boundary._object(p, ('committed', 'first', 'suffix', 'final', 'top'))
    meta = row['session']
    end = meta['committed']
    if not boundary._integer(p['committed'], end, end):
        raise ValueError('probe cursor mismatch')
    # The cuts and suffixes in this panel all start with a full-width window.
    _window(p['first'], meta['reused'], 8, residency)
    _window(p['suffix'], cut, 8, residency)
    if meta['reused'] and p['first'] != p['suffix']:
        raise ValueError('inconsistent restored first window')
    _window(p['final'], end - 1, 1, residency)
    _top(p['top'], meta['pending'])


def _entry_key(request, ids):
    # The model, layout and render are fixed within one worker. The private
    # continuation branch is not the share namespace of the saved prefix.
    scope = tuple(request[k] for k in ('owner', 'workspace', 'revision', 'share', 'generation'))
    return scope, tuple(ids[:request['cut']])


def _read(arm, bundle, diagnostic, reference, residency):
    history_error = None

    def compare(row, ordinal, _rows, _marker):
        nonlocal history_error
        ids = row['ids']
        prefix, a, b = inputs.HISTORY[ordinal // 2]
        if row['finish_reason'] != 'length' or guard.digest(ids[:-1]) != prefix:
            field = 'shared_history'
        else:
            _probe(row, diagnostic['requests'][arm[0]][ordinal]['cut'], residency)
            if guard.digest(ids) == (a if arm[0] == 'A' else b):
                return
            field = 'historical_winner'
        if history_error is None:
            history_error = dict(left='reference', right=arm, request=ordinal, field=field)

    def key(ordinal):
        return _entry_key(diagnostic['requests'][arm[0]][ordinal],
                          diagnostic['specs'][arm]['requests'][ordinal]['prompt_ids'])

    rows, metrics = gdn._read_panel(arm, bundle, diagnostic, reference, device=False,
                                    first=first._profiler(arm, diagnostic), captures=_COLD, hits=_WARM,
                                    revision_miss=None, control=compare, output_fields=('probe',), entry_key=key)
    return rows, metrics, history_error


def _stability(evidence):
    # Same input at the same placement: restored vs recomputed suffix, then
    # the complete witness across fresh processes. No cross-map equality test.
    for arm, rows in evidence.items():
        for i in _COLD:
            diff = session._difference(arm, arm, i, i+1, evidence)
            if diff:
                return diff
            for key in ('suffix', 'final', 'top'):
                if rows[i]['probe'][key] != rows[i+1]['probe'][key]:
                    return dict(left=arm, right=arm, control_request=i, request=i+1, field='restore.'+key)
        if arm[1] == '2':
            previous = arm[0]+'1'
            for i, row in enumerate(rows):
                diff = session._difference(previous, arm, i, i, evidence)
                if diff:
                    return diff
                if row['probe'] != evidence[previous][i]['probe']:
                    return dict(left=previous, right=arm, request=i, field='repeat.probe')
    return first._work_difference(evidence)


def _contrast(a, b):
    # Compare ordered IDs separately from the resident bit. A different hit bit
    # is expected; it is not a change of routing. Only token zero has an x hash.
    activation = routing = moved = None
    for layer, ((x, ra), (y, rb)) in enumerate(zip(a['layers'], b['layers'], strict=True)):
        if x != y and activation is None:
            activation = layer
        for k in range(0, len(ra), 4):
            left, right = int(ra[k:k+4], 16), int(rb[k:k+4], 16)
            if left & 255 != right & 255:
                if routing is None:
                    routing = layer
            elif left != right and moved is None:
                moved = layer
    return dict(pos=a['pos'], first_moved_layer=moved, first_activation_layer=activation,
                first_route_layer=routing)


def _case(index, a, b):
    request, cap = inputs.CASES[index]
    left, right = a['probe'], b['probe']
    x, y = left['top'], right['top']
    if a['ids'][:-1] != b['ids'][:-1] or x[0][0] == y[0][0]:
        raise ValueError('cannot attribute a different history or unchanged pick')
    return dict(request=request, position=cap-1, prompt=a['prompt_tokens'], committed=left['committed'],
                margin_a=x[0][1]-x[1][1], margin_b=y[0][1]-y[1][1],
                swapped=x[0][0] == y[1][0] and x[1][0] == y[0][0],
                **{name: _contrast(left[name], right[name]) for name in ('first', 'suffix', 'final')})


def check(plan, bundles, reference):
    arms = tuple(bundles)
    if not arms or arms != native.ORDER[:len(arms)]:
        raise ValueError('wrong probe order')
    diagnostic = plan['diagnostic']
    inputs.check_plan(diagnostic, reference)
    maps = _maps(plan)
    rows, metrics = {}, {}
    difference = None
    for arm, bundle in bundles.items():
        rows[arm], metrics[arm], error = _read(arm, bundle, diagnostic, reference, maps[arm[0]])
        first._check_host_charge(arm, metrics, _COLD)
        difference = difference or error
    difference = difference or _stability(rows)
    cases = []
    if not difference and arms == native.ORDER:
        cases = [_case(i//2, rows['A1'][i], rows['B1'][i]) for i in _COLD]
    return dict(difference=difference, metrics=dict(arms=metrics), cases=cases)
