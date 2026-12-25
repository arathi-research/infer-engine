"""Grade native restore and prefill-cut brackets. No model or receipt I/O."""
import re

from deep256_panel import need
from deep256_repeat import first_difference
from deep256_replay_fixture import SPLIT, TOTAL, VOCAB


_ORDER = ('C1', 'S1', 'R', 'S2', 'C2')
CUT_ORDER = ('C1', 'T1', 'S1', 'S2', 'T2', 'C2')
ROUTE_ORDER = ('C1', 'D1', 'W1', 'B1', 'B2', 'W2', 'D2', 'C2')
PROBE_ORDER = ('B1', 'P1', 'P2', 'P3', 'P4', 'B2')
PROBES = PROBE_ORDER[1:-1]
TAIL_ARMS = ROUTE_ORDER[1:-1] + PROBES
_BASE = {'arm', 'worker', 'fixture', 'build', 'recipe', 'safe'}
_COMMON = _BASE | {'suffix', 'position', 'proposals', 'input', 'selected', 'emitted', 'finish'}
_SHA256 = re.compile('[0-9a-f]{64}')
_CAP = 64
_WINDOW = 12  # Includes the anchor. Lookup can exceed the MTP width.

# Zero-based coordinates in the registered q4_lite logical image, not addresses.
_QSA = range(3, 40, 4)
_GDN = set(range(40)).difference(_QSA)
_CELLS = range(SPLIT)
_BLOCK = SPLIT - SPLIT % 4
_EXTENTS = {
    'k': (_QSA, _CELLS, 512), 'v': (_QSA, _CELLS, 288), 'k_scale': (_QSA, _CELLS, 16),
    'pooled': (_QSA, range(0, SPLIT, 4), 512), 'tail': (_QSA, range(_BLOCK, SPLIT), 512),
    'dead': (_QSA, (0,), 512), 'block_pos': (_QSA, (_BLOCK - 4,), 4),
    'draft_k': ((40,), _CELLS, 512), 'draft_v': ((40,), _CELLS, 512),
    'draft_k_scale': ((40,), _CELLS, 16), 'draft_v_scale': ((40,), _CELLS, 16),
    'gdn': (_GDN, (SPLIT,), 2097152), 'conv': (_GDN, (SPLIT,), 98304),
    'ple': ((-1,), (SPLIT,), 294912),
    'ple_prev': ((-1,), (SPLIT - 2, SPLIT - 1), 4),
}


def _hash(value):
    return type(value) is str and _SHA256.fullmatch(value) is not None


def _difference(value):
    need(type(value) is dict and value.keys() == {'component', 'layer', 'position', 'byte'},
         'missing or malformed split difference')
    component = value['component']
    need(type(component) is str and component in _EXTENTS, 'unknown split component')
    layers, positions, size = _EXTENTS[component]
    layer, position, byte = value['layer'], value['position'], value['byte']
    need(type(layer) is int and layer in layers and type(position) is int and position in positions
         and type(byte) is int and 0 <= byte < size, 'invalid split coordinates')
    return dict(component=component, layer=layer, position=position, byte=byte)


def _split(s1, r, s2):
    # Each first-byte comparison is against the same synchronized R post-image.
    observations = r['differences']
    need(type(observations) is dict and observations.keys() == {'capture', 'S1', 'S2'},
         'incomplete split comparisons')
    result, known = {}, {}
    for key, row in (('capture', r), ('S1', s1), ('S2', s2)):
        digest = row['capture']
        value = observations[key]
        need((digest == r['restored']) == (value is None), 'split digest and comparison disagree')
        if value is not None:
            value = _difference(value)
            need(known.setdefault(digest, value) == value, 'contradictory split comparisons')
        result[key] = value
    return result


def _ids(values, low, high):
    return (type(values) in (tuple, list) and low <= len(values) <= high
            and all(type(v) is int and 0 <= v < VOCAB for v in values))


def _window(row, arm):
    drafts, selected, emitted = row['proposals'], row['selected'], row['emitted']
    need(type(row['position']) is int and row['position'] == TOTAL
         and _ids(drafts, 0, _WINDOW - 1) and _ids(selected, 1, _WINDOW)
         and len(selected) == len(drafts) + 1, arm + ': invalid first verifier window')
    need(_ids(emitted, 2, _CAP) and row['finish'] in ('stop', 'length')
         and (row['finish'] != 'length' or len(emitted) == _CAP), arm + ': invalid completion')
    # The first generated ID anchors the first speculative window. The greedy
    # commit ends at the first rejected proposal, bonus token or earlier stop.
    for i, token in enumerate(selected):
        if i + 1 == len(emitted):
            break
        need(emitted[i + 1] == token, arm + ': inconsistent greedy commit')
        if i == len(drafts) or token != drafts[i]:
            break


def _identity(fixture, build, recipe):
    identity = dict(fixture=fixture, build=build, recipe=recipe)
    need(all(map(_hash, identity.values())), 'invalid frozen replay identity')
    return identity


def _attest(row, arm, identity):
    need(row['safe'] is True and all(row[k] == v for k, v in identity.items()),
         arm + ': unsafe or unmatched replay')
    worker = row['worker']
    need(type(worker) is str and worker and worker == worker.strip(), arm + ': invalid worker')
    return worker


def validate_route(row, arm):
    route = row.get('route')
    need(type(route) is dict and route.keys() == {'native', 'path', 'widths'},
         'missing or malformed tail evidence')
    native, path, widths = route['native'], route['path'], route['widths']
    need(native in ('batch', 'windows') and path == {'D': native, 'W': 'windows', 'B': 'batch', 'P': 'batch'}[arm[0]],
         'unexpected tail path')
    need(type(widths) is list and all(type(n) is int and n > 0 for n in widths)
         and sum(widths) == TOTAL - 1 - SPLIT and (path != 'windows' or max(widths) <= _WINDOW),
         'invalid completed tail chunks')
    if arm in PROBES:
        samples = row.get('residuals')
        need(type(samples) is list and len(samples) == TOTAL - SPLIT and all(map(_hash, samples)),
             'invalid prefill samples')


def require_batch(row):
    need(row['route'] == dict(native='windows', path='batch', widths=[TOTAL - 1 - SPLIT]),
         'forced batch changed shape or native dispatch')


def _validate(rows, identity, order=_ORDER):
    need(type(rows) in (tuple, list) and len(rows) == len(order), 'expected one replay bracket')
    workers = set()
    head = None
    for arm, row in zip(order, rows, strict=True):
        need(type(row) is dict and row.get('arm') == arm, 'unexpected replay order')
        if head is None:
            head = 'logits' if 'logits' in row else 'reduction'
        expected = _COMMON | {head}
        if arm in TAIL_ARMS:
            expected.add('route')
            validate_route(row, arm)
            if arm in PROBES:
                expected.add('residuals')
            if order == PROBE_ORDER:
                require_batch(row)
        hashes = ['suffix', 'input', head]
        if arm in ('S1', 'R', 'S2'):
            hashes.append('capture')
            expected.add('capture')
        if arm == 'R':
            hashes.append('restored')
            expected.update(('restored', 'differences'))
        need(row.keys() == expected, arm + ': missing or unexpected replay fields')
        worker = _attest(row, arm, identity)
        need(worker not in workers, arm + ': reused worker')
        workers.add(worker)
        need(all(_hash(row[k]) for k in hashes), arm + ': invalid observation digest')
        _window(row, arm)
    return head


def _tokens(left, right, stage):
    a, b = left[stage], right[stage]
    slot = first_difference(a, b)
    if slot is None:
        return None
    if slot > min(len(a), len(b)):
        return dict(stage=stage + '_count')
    return dict(stage=stage, slot=slot)


def _compare(left, right, head):
    """Only the earliest comparable divergence; ID slots are one-based."""
    if left['suffix'] != right['suffix']:
        return dict(stage='suffix')
    if left['emitted'][0] != right['emitted'][0]:
        return dict(stage='emitted', slot=1)
    if difference := _tokens(left, right, 'proposals'):
        return difference
    for stage in ('input', head):
        if left[stage] != right[stage]:
            return dict(stage=stage)
    for stage in ('selected', 'emitted'):
        if difference := _tokens(left, right, stage):
            return difference
    if left['finish'] != right['finish']:
        return dict(stage='finish')
    return None


def cut_decision(rows, *, fixture, build, recipe, decode, expected):
    """Epoch 33: separate the prefill cut from the snapshot on the same cut."""
    head = _validate(rows, _identity(fixture, build, recipe), CUT_ORDER)
    c1, t1, s1, s2, t2, c2 = rows
    drift = dict(cold=_compare(c1, c2, head), cut=_compare(t1, t2, head),
                 capture=(dict(stage='capture') if s1['capture'] != s2['capture']
                          else _compare(s1, s2, head)))
    cut = capture = None
    if any(drift.values()):
        verdict = 'drift'
    else:
        cut = _compare(c1, t1, head)
        capture = _compare(t1, s1, head)
        if cut and capture:
            verdict = 'both'
        elif cut:
            verdict = 'cut'
        elif capture:
            verdict = 'capture'
        else:
            verdict = 'not_reproduced'

    exact, length = _quality(rows, decode, expected)
    return dict(passed=verdict == 'not_reproduced' and all(exact.values()), verdict=verdict,
                drift=drift, cut=cut, capture=capture, exact=exact, length=length)


def _quality(rows, decode, expected):
    exact, length = {}, []
    for row in rows:
        arm, ids = row['arm'], row['emitted']
        if row['finish'] == 'length':
            length.append(arm)
            exact[arm] = False
        else:
            need(decode(ids[-1:]) in ('<|im_end|>', '<|endoftext|>'), 'unrecognized terminal ID')
            exact[arm] = decode(ids[:-1]).strip() == expected
    return exact, length


def route_decision(rows, *, fixture, build, recipe, decode, expected):
    """Epoch 35: compare actual tail routes only after validating their controls."""
    head = _validate(rows, _identity(fixture, build, recipe), ROUTE_ORDER)
    cold, default, windows, batch = rows[:4]

    def control(left, right):
        if left.get('route') != right.get('route'):
            return dict(stage='route')
        return _compare(left, right, head)

    drift = {left['arm'][0]: control(left, right)
             for left, right in zip(rows[:4], reversed(rows[4:]), strict=True)}
    routes = {r['arm']: r['route'] for r in rows if 'route' in r}
    native = default['route']['native']
    forced = windows if native == 'windows' else batch
    route = boundary = baseline = None
    if any(drift.values()):
        verdict = 'drift'
    elif any(r['native'] != native for r in routes.values()) or control(default, forced):
        verdict = 'default_mismatch'
    else:
        route = _compare(windows, batch, head)
        boundary = _compare(cold, batch, head)
        baseline = _compare(cold, default, head)
        if route and boundary:
            verdict = 'both'
        elif route:
            verdict = 'route'
        elif boundary:
            verdict = 'boundary'
        else:
            verdict = 'not_reproduced'
    exact, length = _quality(rows, decode, expected)
    return dict(passed=verdict == 'not_reproduced' and all(exact.values()), verdict=verdict,
                drift=drift, routes=routes, windows_vs_batch=route, cold_vs_batch=boundary,
                cold_vs_default=baseline, exact=exact, length=length)


def _probe_difference(probes, head):
    # Compare every probe to the first, not just adjacent runs. Different
    # pairs can diverge at different points in the same bracket.
    for offset, values in enumerate(zip(*(row['residuals'] for row in probes), strict=True)):
        if len(set(values)) > 1:
            return dict(stage='cut' if offset == 0 else 'tail', position=SPLIT - 1 + offset)

    stages = ('suffix', 'anchor', 'proposals', 'input', head, 'selected', 'emitted', 'finish')

    def priority(diff):
        stage = diff['stage'].removesuffix('_count')
        if stage == 'emitted' and diff.get('slot') == 1:
            stage = 'anchor'
        return stages.index(stage), diff.get('slot', _CAP + 1)

    differences = (_compare(probes[0], row, head) for row in probes[1:])
    return min(filter(None, differences), key=priority, default=None)


def probe_decision(rows, *, fixture, build, recipe, decode, expected):
    """Epoch 37: distinguish sampled instability from a readback-dependent result."""
    head = _validate(rows, _identity(fixture, build, recipe), PROBE_ORDER)
    probes = rows[1:-1]
    first = _probe_difference(probes, head)
    control = _compare(rows[0], rows[-1], head)
    variants = len({row['suffix'] for row in probes})
    between = None
    if first:
        verdict = 'suffix_reproduced' if variants > 1 else 'other_probe_drift'
    elif control:
        verdict = 'control_only'
    else:
        between = _compare(rows[0], probes[0], head)
        verdict = 'probe_mismatch' if between else 'not_reproduced'
    exact, length = _quality(rows, decode, expected)
    return dict(passed=verdict == 'not_reproduced' and all(exact.values()), verdict=verdict,
                first=first, control=control, between=between, probe_suffix_variants=variants,
                control_suffix_variants=len({rows[0]['suffix'], rows[-1]['suffix']}),
                exact=exact, length=length)


def early_stop(row, *, fixture, build, recipe):
    """Grade only a direct native_split Difference, never a partial bracket.

    R's invalidated cursors forbid suffix/verifier work and later arms. Supply
    the R identity, worker and safety attestation as in decision, plus only
    difference. An exception or absent Difference is not evidence of divergence.
    """
    identity = _identity(fixture, build, recipe)
    need(type(row) is dict and row.keys() == _BASE | {'difference'} and row['arm'] == 'R',
         'invalid direct restore failure receipt')
    _attest(row, 'R', identity)
    return dict(passed=False, verdict='round_trip', round_trip=_difference(row['difference']))


def decision(rows, *, fixture, build, recipe):
    """Grade normalized private dicts against three frozen SHA-256 hexdigests.

    fixture is ReplayFixture.fixture_sha256. Build binds source/toolchain/binary;
    recipe binds model/draft/tokenizer/device and settings. Each row repeats these
    identities, arm and unique worker string. safe=True attests producer fences,
    valid extents and safety gates. Hash only defined state after the suffix and
    at capture (S/R) and restored (R). R.differences maps capture/S1/S2 to the
    native first Difference dict vs restored, or explicit None for equality.
    A complete bracket may reveal a difference on offline comparison; for
    an immediate native failure use early_stop instead, never fill later rows.

    At position TOTAL supply active proposal IDs, input digest, exactly one head
    digest (logits or actual reduction inputs), and selected IDs for every row.
    emitted includes the anchor; finish is stop or length. Persist private evidence
    before calling. Invalid receipts raise deep256_panel.Invalid; only the returned
    aggregate is public. A match is fixture-local, not release qualification.
    """
    head = _validate(rows, _identity(fixture, build, recipe))
    c1, s1, r, s2, c2 = rows
    split = _split(s1, r, s2)
    direct = split.pop('capture')
    drift = dict(cold=_compare(c1, c2, head),
                 segmented=(dict(stage='capture') if s1['capture'] != s2['capture']
                            else _compare(s1, s2, head)))
    length = [arm for arm, row in zip(_ORDER, rows) if row['finish'] == 'length']
    segmentation = restore = None
    if any(drift.values()):
        verdict = 'drift'
    else:
        # Equal flanks permit one representative per control pair. A different
        # pre-save image is upstream of restore, even if R later matches S.
        segmentation = _compare(c1, s1, head)
        if direct:
            verdict = 'round_trip'
        elif r['capture'] != s1['capture']:
            verdict = 'capture_drift'
        else:
            restore = _compare(s1, r, head)
            if restore:
                verdict = 'restore'
            elif segmentation:
                verdict = 'segmentation'
            else:
                verdict = 'length' if length else 'match'
    return dict(passed=verdict == 'match', verdict=verdict, drift=drift, round_trip=direct,
                split=split, segmentation=segmentation, restore=restore, length=length)
