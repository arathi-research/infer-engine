"""Validate private session captures without granting execution or grading authority."""

from time import monotonic_ns

import native_boundary as boundary
import native_coding as coding
import native_inputs as inputs
import native_session_inputs as sessions
import native_worker as worker


_ARITHMETIC = (0, 1, 3, 4, 5, 9, 12)
_CONTINUATIONS = (6, 8)
_REPAIR = (10, 11)
_CAPTURE = (0, 10)
_HITS = (0, 1, 3, 11)
_CACHE_BYTES = sessions.CACHE_MIB << 20
_TRIAL_NS = worker.TRIAL_SECONDS * 10**9
_MAX_NS = (1 << 63) - 1
_OUTPUT_FIELDS = ('ids', 'text', 'prompt_tokens', 'completion_tokens', 'finish_reason', 'stop_id')
_CURSOR_FIELDS = ('committed', 'pending')
_CACHE_FIELDS = ('op', 'reused', 'captured_bytes', 'restored_bytes', 'cache_bytes')
_TIME_FIELDS = ('first_ns', 'elapsed_ns')


def _rows(bundle, count):
    boundary._object(bundle, ('output',))
    data = bundle['output']
    if (type(data) is not bytes or not 0 < len(data) <= worker.MAX_OUTPUT or
            b'\r' in data or b'\0' in data or data.startswith(b'\xef\xbb\xbf') or b'\n\xef\xbb\xbf' in data):
        raise ValueError('invalid session JSONL framing or size')
    try:
        return worker._rows(data, count)
    except (ValueError, RecursionError):
        raise ValueError('invalid session JSONL records') from None


def _completion(row, spec, position, reference):
    ids, text, stop = row['ids'], row['text'], row['stop_id']
    prompt, limit = len(spec['prompt_ids']), spec['max_tokens']
    if (not boundary._tokens(ids, 0, limit) or any(t in boundary._STOPS for t in ids) or
            not boundary._integer(row['prompt_tokens'], prompt, prompt) or
            not boundary._integer(row['completion_tokens'], len(ids), len(ids)) or type(text) is not str):
        raise ValueError('invalid session output or decoding')
    try:
        decoded = reference.decode(ids)
    except (ValueError, TypeError, LookupError):
        raise ValueError('invalid session output or decoding') from None
    if decoded != text:
        raise ValueError('invalid session output or decoding')
    if position + prompt + limit > inputs._CONTEXT:
        raise ValueError('session completion exceeds frozen context')
    length = len(ids) == limit
    valid_stop = stop is None if length else type(stop) is int and stop in boundary._STOPS
    if row['finish_reason'] != ('length' if length else 'stop') or not valid_stop:
        raise ValueError('invalid session terminal')
    # The visible tail of a length finish is pending; a stop is never committed.
    return position + prompt + len(ids) - length, ids[-1] if length else None


def _metadata(meta, request, committed, pending, extra_fields=()):
    boundary._object(meta, _CURSOR_FIELDS + _CACHE_FIELDS + _TIME_FIELDS + extra_fields)
    if meta['op'] != request['op']:
        raise ValueError('invalid session operation or partition')
    if (not boundary._integer(meta['committed'], committed, committed) or
            not inputs._same(meta['pending'], pending)):
        raise ValueError('invalid session cursor or pending token')
    if (not boundary._integer(meta['elapsed_ns'], 1, _TRIAL_NS) or
            not boundary._integer(meta['first_ns'], 1, meta['elapsed_ns'])):
        raise ValueError('invalid session elapsed or first-token duration')
    if (not boundary._integer(meta['reused'], 0, request['cut']) or
            not boundary._integer(meta['captured_bytes'], 0, _CACHE_BYTES) or
            not boundary._integer(meta['restored_bytes'], 0, 2 * _CACHE_BYTES) or
            not boundary._integer(meta['cache_bytes'], 0, _CACHE_BYTES)):
        raise ValueError('invalid session image counts or byte bounds')


def _control(row, ordinal, rows, marker):
    text = row['text']
    if ordinal == 2:
        expected = marker
    else:
        if marker in text.lower():
            raise ValueError('private marker present outside its session control')
        expected = inputs._ANSWER if ordinal in _ARITHMETIC else None
    if expected is not None and (text != expected or row['stop_id'] != boundary._STOPS[1]):
        raise ValueError('incorrect session arithmetic or isolated marker control')
    if ordinal == 7 and (row['finish_reason'] != 'length' or row['ids'] != rows[5]['ids'][:1]):
        raise ValueError('incorrect session pending-token control')


def _read_panel(arm, bundle, diagnostic, reference, *, continuations, control, cache, extra_fields=(),
                output_fields=()):
    requests = diagnostic['requests'][arm[0]]
    rows = _rows(bundle, len(requests))
    specs = diagnostic['specs'][arm]['requests']
    committed = elapsed = 0
    pending = None
    report = []
    fields = ('committed',) + _CACHE_FIELDS + _TIME_FIELDS + extra_fields
    for ordinal, (row, request, spec) in enumerate(zip(rows, requests, specs, strict=True)):
        boundary._object(row, _OUTPUT_FIELDS + ('session',) + output_fields)
        start = committed + (pending is not None) if ordinal in continuations else 0
        committed, pending = _completion(row, spec, start, reference)
        meta = row['session']
        _metadata(meta, request, committed, pending, extra_fields)
        control(row, ordinal, rows, diagnostic['marker'])
        cache(ordinal, request, meta)
        elapsed += meta['elapsed_ns']
        report.append({**{k: row[k] for k in ('prompt_tokens', 'completion_tokens', 'finish_reason')},
                       **{k: meta[k] for k in fields}})
    if elapsed > _TRIAL_NS:
        raise ValueError('session elapsed durations exceed worker bound')
    return rows, dict(rows=report, elapsed_ns=elapsed)


def _read_rows(arm, bundle, diagnostic, reference, *, continuations, captures, hits, control):
    image = retained = 0

    def cache(ordinal, request, meta):
        nonlocal image, retained
        if request['op'] == 'reset':
            image = retained = 0
        capture = arm[0] == 'B' and ordinal in captures
        if capture:
            image, retained = meta['captured_bytes'], meta['cache_bytes']
            if not 0 < image < retained:
                raise ValueError('invalid retained session image charge')
        hit = arm[0] == 'B' and ordinal in hits
        # A restore uploads exactly the captured CUDA payload, then reads all
        # of it back. Host-only state and metadata are retained, not transferred.
        if (meta['reused'] != (request['cut'] if hit else 0) or
                meta['captured_bytes'] != (image if capture else 0) or
                meta['restored_bytes'] != (2 * image if hit else 0) or
                meta['cache_bytes'] != retained):
            raise ValueError('invalid session capture, scope hit, transfer size or reset')

    return _read_panel(arm, bundle, diagnostic, reference, continuations=continuations,
                       control=control, cache=cache)


def _read(arm, bundle, diagnostic, reference):
    return _read_rows(arm, bundle, diagnostic, reference, continuations=_CONTINUATIONS,
                      captures=_CAPTURE, hits=_HITS, control=_control)


def _difference(left, right, control, ordinal, evidence):
    a, b = evidence[left][control], evidence[right][ordinal]
    result = dict(left=left, right=right, control_request=control, request=ordinal)
    for field in _OUTPUT_FIELDS:
        if a[field] != b[field]:
            if field == 'ids':
                result['position'] = next((i for i, (x, y) in enumerate(zip(a[field], b[field])) if x != y),
                                          min(len(a[field]), len(b[field])))
            return dict(result, field=field)
    fields = _CURSOR_FIELDS
    if left[0] == right[0] and control == ordinal:
        fields += _CACHE_FIELDS
    for field in fields:
        if a['session'][field] != b['session'][field]:
            return dict(result, field=field)
    return None


def _compare_rows(evidence, nrows, repeated):
    earlier = []
    for arm in evidence:
        for ordinal in range(nrows):
            for left in earlier:
                change = _difference(left, arm, ordinal, ordinal, evidence)
                if change is not None:
                    return change
            for target, control in repeated:
                if ordinal == target:
                    change = _difference(arm, arm, control, ordinal, evidence)
                    if change is not None:
                        return change
        earlier.append(arm)
    return None


def _compare(evidence):
    # Repeated arithmetic and cold/warm repairs have different cache metadata.
    repeated = tuple((ordinal, _ARITHMETIC[0]) for ordinal in _ARITHMETIC[1:])
    return _compare_rows(evidence, sessions.NROWS, repeated + ((_REPAIR[1], _REPAIR[0]),))


def validate_grade(verdict):
    """Validate the sanitized, timed verdict without rerunning its two checks."""
    boundary._object(verdict, ('checks', 'primary', 'holdout', 'verified', 'elapsed_ns'))
    if (not boundary._integer(verdict['checks'], 2, 2) or
            any(type(verdict[k]) is not bool for k in ('primary', 'holdout', 'verified')) or
            verdict['verified'] is not (verdict['primary'] and verdict['holdout']) or
            not boundary._integer(verdict['elapsed_ns'], 1, _MAX_NS)):
        raise ValueError('invalid session coding verdict')


def verified_rates(metrics, verdict):
    """Illustrative verified/hour per repair row, after clean handback only."""
    validate_grade(verdict)
    arms = metrics['arms']
    if arms.keys() != set(inputs.ORDER):
        raise ValueError('session rates require all arms')
    return {arm: {label: 3600 * 10**9 * verdict['verified'] /
                         (arms[arm]['rows'][ordinal]['elapsed_ns'] + verdict['elapsed_ns'])
                  for label, ordinal in zip(('cold', 'warm'), _REPAIR, strict=True)}
            for arm in inputs.ORDER}


def check(diagnostic, bundles, reference, *, grade=False):
    """Check a nonempty arm prefix; malformed evidence raises, divergence is reported.

    Callers verify the plan digest and bundle seals. Only the live finalizer after
    verified clean stock handback may pass grade=True; replay never grades.
    """
    if type(bundles) is not dict or type(grade) is not bool:
        raise ValueError('invalid session inventory')
    arms = tuple(bundles)
    if not arms or arms != inputs.ORDER[:len(arms)]:
        raise ValueError('invalid session arm order')
    sessions.check_plan(diagnostic, reference)
    evidence, metrics = {}, {}
    for arm, bundle in bundles.items():
        evidence[arm], metrics[arm] = _read(arm, bundle, diagnostic, reference)
    difference = _compare(evidence)
    verdict = None
    if grade:
        if arms != inputs.ORDER or difference is not None or type(reference) is not coding.Reference:
            raise ValueError('session grading requires a full exact comparison and authentic tokenizer')
        start = monotonic_ns()
        _, verified = coding._grade_submission(*coding.CASE, evidence['A1'][_REPAIR[0]]['text'])
        verdict = dict(verified, elapsed_ns=monotonic_ns() - start)
        validate_grade(verdict)
    return dict(difference=difference, metrics=dict(arms=metrics), coding=verdict)
