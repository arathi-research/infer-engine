"""Offline comparison of arm-bound verifier and batched prefill evidence."""

from itertools import combinations
from math import isfinite, sqrt
from struct import Struct

import native_boundary as boundary
import native_coding as coding
import native_inputs as inputs
import native_worker as worker


_F32 = Struct('<f')
_ROW_BYTES = boundary._VOCAB * _F32.size
_ROUTE_BYTES = 40 * 8 * 2
_CHUNK = 2048
_MIN_FREE_MIB = 1536
_COUNTER_MAX = (1 << 63) - 1
_STUDY_FIELDS = ('binding', 'generation', 'mode', 'slots', 'prompt', 'limit', 'prefix',
                 'windows', 'picks', 'routes', 'committed', 'pending', 'prefill_ns', 'total_ns',
                 'free_mib')
_PREFIX_FIELDS = ('tokens', 'chunks', 'resident', 'streamed', 'cpu', 'readings')


def _plan(plan, reference):
    # The owner authenticates the original plan/profile, the new bindings (including
    # the fixed 13 workers), and each bundle's seal. None can be inferred from raw logits.
    boundary._object(plan, ('source', 'binaries', 'model', 'marker', 'requests', 'specs'))
    boundary._object(plan['binaries'], ('reference', 'native'))
    boundary._object(plan['specs'], inputs.ORDER)
    marker = plan['marker']
    if not boundary._hex(marker, 12) or plan['binaries']['reference'] == plan['binaries']['native']:
        raise ValueError('invalid study plan identities')
    arithmetic = dict(prompt=inputs._ARITHMETIC, max_tokens=24)
    expected = [arithmetic,
                dict(prompt='Reply with only this exact code, without punctuation or explanation: ' + marker,
                     max_tokens=24),
                arithmetic, dict(arithmetic, max_tokens=1), coding.prepare(*coding.CASE)]
    if not inputs._same(plan['requests'], expected):
        raise ValueError('study requests do not match the diagnostic')
    requests = []
    for i, request in enumerate(expected):
        text, ids = reference.render(request)
        if (type(text) is not str or not text or not boundary._tokens(ids, 1, inputs._CONTEXT - 1) or
                reference.decode(ids) != text or (i != 1 and marker in text.lower())):
            raise ValueError('invalid study prompt rendering')
        requests.append(dict(prompt_ids=ids, max_tokens=request['max_tokens']))
    if (any(requests[i]['prompt_ids'] != requests[0]['prompt_ids'] for i in (2, 3)) or
            sum(len(r['prompt_ids']) + r['max_tokens'] for r in requests) > 8192):
        raise ValueError('invalid study prompt history or budget')
    first = plan['specs']['A1']
    boundary._spec(first)
    residency = first['residency']
    policies = set()
    for arm, spec in plan['specs'].items():
        if spec is not first:
            boundary._spec(spec)
        role = 'reference' if arm[0] == 'A' else 'native'
        if (spec['source'] != plan['source'] or spec['model'] != plan['model'] or
                spec['binary'] != plan['binaries'][role] or spec['context'] != inputs._CONTEXT or
                not inputs._same(spec['requests'], requests) or spec['residency'] != residency):
            raise ValueError('study plan arm drift')
        policies.add(spec['policy'])
    if len(policies) != len(inputs.ORDER) or sum(map(len, residency)) != inputs._SLOTS:
        raise ValueError('invalid study policy or slot count')
    return requests, tuple(frozenset(layer) for layer in residency)


def _jsonl(data, count, bound):
    if (type(data) is not bytes or not 0 < len(data) <= bound or b'\r' in data or b'\0' in data or
            data.startswith(b'\xef\xbb\xbf') or b'\n\xef\xbb\xbf' in data):
        raise ValueError('invalid study JSONL framing or size')
    try:
        return worker._rows(data, count)
    except (ValueError, RecursionError):
        raise ValueError('invalid study JSONL records') from None


def _routes(value, count, residency):
    if not boundary._hex(value, count * _ROUTE_BYTES * 2):
        raise ValueError('invalid study route encoding or count')
    data = bytes.fromhex(value)
    offset = 0
    # Each retained position is one route row, layer-major with eight LE words per layer.
    for _ in range(count):
        for gpu in residency:
            seen = set()
            for _ in range(8):
                expert, hit = data[offset], data[offset + 1]
                offset += 2
                if hit != (expert in gpu) or expert in seen:
                    raise ValueError('invalid study route or placement')
                seen.add(expert)
    return data


def _argmax(scores):
    best, token = float('-inf'), -1
    for i, (value,) in enumerate(_F32.iter_unpack(scores)):
        if not isfinite(value):
            raise ValueError('nonfinite study logits')
        if value > best:  # CUDA's greedy reduction breaks ties at the lowest token ID.
            best, token = value, i
    return token


def _prefix(prefix, tokens):
    boundary._object(prefix, _PREFIX_FIELDS)
    if any(not boundary._integer(value, 0, _COUNTER_MAX) for value in prefix.values()):
        raise ValueError('invalid study prefix counter')
    if (prefix['tokens'] != tokens or prefix['chunks'] != (tokens + _CHUNK - 1) // _CHUNK or
            prefix['cpu'] or prefix['readings'] or bool(prefix['resident'] or prefix['streamed']) != bool(tokens)):
        raise ValueError('invalid study prefix work or CPU balancing')


def _repair(row, request, marker, reference):
    # Unlike the fixed controls, a repair is not forced. Either native stop
    # ID (or using the entire allowance) is valid if the witness agrees.
    boundary._object(row, ('text', 'ids', 'prompt_tokens', 'completion_tokens', 'finish_reason', 'stop_id'))
    ids, stop = row['ids'], row['stop_id']
    limit = request['max_tokens']
    if (not boundary._tokens(ids, 0, limit) or any(t in boundary._STOPS for t in ids) or
            not inputs._same(row['prompt_tokens'], len(request['prompt_ids'])) or
            not inputs._same(row['completion_tokens'], len(ids)) or type(row['text']) is not str or
            reference.decode(ids) != row['text'] or marker in row['text'].lower()):
        raise ValueError('invalid study repair output or decoding')
    if len(ids) == limit:
        valid = row['finish_reason'] == 'length' and stop is None
    else:
        valid = row['finish_reason'] == 'stop' and type(stop) is int and stop in boundary._STOPS
    if not valid:
        raise ValueError('invalid study repair terminal')


def _read(arm, files, binding, plan, requests, residency, reference):
    boundary._object(files, ('output', 'study', 'logits'))
    count = len(requests)
    rows = _jsonl(files['output'], count, worker.MAX_OUTPUT)
    inputs.check_controls(plan, rows, reference, through=count - 1)
    _repair(rows[-1], requests[-1], plan['marker'], reference)
    # The longest route string is one row per possible pick; each JSON line
    # additionally carries at most one max-width list of token IDs and fixed metadata.
    bound = sum(r['max_tokens'] * (_ROUTE_BYTES * 2 + 8) + 4096 for r in requests)
    study = _jsonl(files['study'], count, bound)
    if type(files['logits']) is not bytes or len(files['logits']) != count * _ROW_BYTES:
        raise ValueError('invalid study logits size')
    buf = memoryview(files['logits'])
    logits = []
    batched = arm[0] == 'B'
    for index, (request, row, evidence) in enumerate(zip(requests, rows, study, strict=True)):
        boundary._object(evidence, _STUDY_FIELDS)
        prompt, limit = len(request['prompt_ids']), request['max_tokens']
        stopped = row['finish_reason'] == 'stop'
        picks = row['ids'] + [row['stop_id']] if stopped else row['ids']
        pending = -1 if stopped else picks[-1]
        windows = (1 if batched else (prompt + 7) // 8) + len(picks) - 1
        for key, expected in (('binding', binding), ('generation', index + 1),
                              ('mode', 'batched' if batched else 'verifier'), ('slots', inputs._SLOTS),
                              ('prompt', prompt), ('limit', limit), ('windows', windows), ('picks', picks),
                              ('committed', prompt + len(picks) - 1), ('pending', pending)):
            if not inputs._same(evidence[key], expected):
                raise ValueError('study witness disagrees with planned or emitted work')
        _prefix(evidence['prefix'], prompt - 1 if batched else 0)
        if (not boundary._integer(evidence['prefill_ns'], 1, _COUNTER_MAX) or
                not boundary._integer(evidence['total_ns'], evidence['prefill_ns'], _COUNTER_MAX) or
                not boundary._integer(evidence['free_mib'], _MIN_FREE_MIB, _COUNTER_MAX)):
            raise ValueError('invalid study clock or post-fence GPU reserve')
        evidence['routes'] = _routes(evidence['routes'], len(picks), residency)
        scores = buf[index * _ROW_BYTES:(index + 1) * _ROW_BYTES]
        if _argmax(scores) != picks[0]:
            raise ValueError('study logits argmax disagrees with the prompt-end pick')
        logits.append(scores)
    return rows, study, logits


def _error(a, b):
    # Fast byte comparison handles same-path repeatability and signed zero.
    if a == b:
        return False, 0., 0.
    delta_l1 = delta_l2 = scale_l1 = scale_l2 = 0.
    for (x,), (y,) in zip(_F32.iter_unpack(a), _F32.iter_unpack(b), strict=True):
        delta = x - y
        delta_l1 += abs(delta)
        delta_l2 += delta * delta
        scale_l1 += abs(x)
        scale_l2 += x * x
    # For an all-zero reference, report unit relative error against the entire
    # nonzero signal, rather than a non-JSON infinity. Two zero signals agree.
    l1 = delta_l1 / scale_l1 if scale_l1 else float(bool(delta_l1))
    rms = sqrt(delta_l2 / scale_l2) if scale_l2 else float(bool(delta_l2))
    return True, l1, rms


def _divergence(a, b, same_path, different_logits, l1, position):
    if a['picks'][0] != b['picks'][0]:
        return position, 'picks'
    if same_path and different_logits:
        # The score is on the matched prompt-end input and must agree bitwise.
        return position, 'logits'
    if l1 > .01:
        return position, 'relative_l1'
    if (same_path and a['routes'] != b['routes']) or a['picks'] != b['picks']:
        for i, (x, y) in enumerate(zip(a['picks'], b['picks'])):
            if same_path:
                offset = i * _ROUTE_BYTES
                if a['routes'][offset:offset + _ROUTE_BYTES] != b['routes'][offset:offset + _ROUTE_BYTES]:
                    return position + i, 'routes'
            if x != y:
                return position + i, 'picks'
        # Only the capped reset control may legally end before the other history
        # without an earlier changed pick: the two validated requests have different caps.
    return None


def _compare(arms, requests, evidence, scores):
    max_l1 = max_rms = 0.
    first = None
    for request, spec in enumerate(requests):
        pairs = [(left, request, right) for left, right in combinations(arms, 2)]
        if request in (2, 3):
            pairs.extend((arm, 0, arm) for arm in arms)
        for left, control, right in pairs:
            # For cross-path error, normalize against the verifier flank even
            # when it was executed after the batched arm.
            if left[0] == 'B' and right[0] == 'A':
                left, right = right, left
            different_logits, l1, rms = _error(scores[left][control], scores[right][request])
            max_l1, max_rms = max(max_l1, l1), max(max_rms, rms)
            change = _divergence(evidence[left][control], evidence[right][request], left[0] == right[0],
                                 different_logits, l1, len(spec['prompt_ids']) - 1)
            if change:
                position, field = change
                key = request, position
                if first is None or key < first[0]:
                    first = key, dict(left=left, right=right, control_request=control, request=request,
                                      position=position, field=field)
    return first[1] if first else None, max_l1, max_rms


def check(diagnostic, bundles, bindings, reference, *, grade=False):
    """Validate an ordered arm prefix; grade one matched full comparison only on request.

    Callers authenticate execution, seals, diagnostic plan and the four fresh bindings.
    A well-formed divergent run returns a sanitized difference; invalid evidence raises.
    Durations include observer effects and never constitute a timing or deployment result.
    """
    if type(bundles) is not dict or type(grade) is not bool:
        raise ValueError('invalid study inventory')
    arms = tuple(bundles)
    if not arms or arms != inputs.ORDER[:len(arms)]:
        raise ValueError('invalid study arm order')
    boundary._object(bindings, inputs.ORDER)
    if (any(not boundary._hex(value, 64) for value in bindings.values()) or
            len(set(bindings.values())) != len(inputs.ORDER)):
        raise ValueError('invalid or reused study binding')
    requests, residency = _plan(diagnostic, reference)
    evidence, scores, sizes = {}, {}, {}
    submission = None
    for arm, files in bundles.items():
        rows, evidence[arm], scores[arm] = _read(arm, files, bindings[arm], diagnostic, requests,
                                                residency, reference)
        if arm == 'B1':
            submission = rows[-1]['text']
        sizes[arm] = {name: len(data) for name, data in files.items()}
    difference, l1, rms = _compare(arms, requests, evidence, scores)
    prompt_ns = {arm: [r['prefill_ns'] for r in entries] for arm, entries in evidence.items()}
    totals = {arm: sum(times) for arm, times in prompt_ns.items()}
    drift = {path: abs(totals[path + '2'] - totals[path + '1']) / min(totals[path + '1'], totals[path + '2'])
             for path in ('A', 'B') if path + '2' in totals}
    verdict = None
    if arms == inputs.ORDER and difference is None and grade:
        if type(reference) is not coding.Reference:
            raise ValueError('grading requires the authentic project tokenizer')
        _, verdict = coding._grade_submission(*coding.CASE, submission)
    return dict(difference=difference, coding=verdict,
                metrics=dict(arms=sizes, max_relative_l1=l1, max_relative_rms=rms,
                             prompt_ns=prompt_ns, timing_drift=drift),
                timing=False, deployment=False)
