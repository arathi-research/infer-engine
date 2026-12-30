"""Validate and score one private long-context session capture."""
import deep256_campaign_guard as guard
import native_boundary as boundary
import native_coding as coding
import native_inputs as native
import native_long_inputs as fixture
import native_session_oracle as session
import native_worker as worker

_MAX_NS = worker.trial_seconds(guard.NATIVE_LONG) * 10**9
_FIELDS = session._CURSOR_FIELDS + session._CACHE_FIELDS + session._TIME_FIELDS + (
    'gdn_mode', 'capture_ns', 'restore_ns', 'gdn_device_bytes', 'gdn_d2d_bytes', 'gdn_status_bytes')


def _rows(bundle):
    boundary._object(bundle, ('output',))
    data = bundle['output']
    if (type(data) is not bytes or not 0 < len(data) <= worker.MAX_OUTPUT or b'\r' in data or b'\0' in data or
            data.startswith(b'\xef\xbb\xbf') or b'\n\xef\xbb\xbf' in data):
        raise ValueError('invalid long output framing or size')
    try:
        return worker._rows(data, fixture.NROWS)
    except (ValueError, RecursionError, UnicodeDecodeError):
        raise ValueError('invalid long output records') from None


def _normalized(text):
    return ' '.join(text.casefold().split())


def check(diagnostic, bundle, reference):
    """Malformed captures raise; well-formed incorrect answers return a sanitized mismatch."""
    if type(reference) is not coding.Reference:
        raise ValueError('expected official long renderer')
    fixture.check_plan(diagnostic, reference)
    return _measure(diagnostic, _rows(bundle), reference)


def _measure(diagnostic, rows, reference):
    requests = diagnostic['requests']['A']
    specs = diagnostic['specs']['A1']['requests']
    committed = elapsed = image = retained = pending_prefill = 0
    pending = None
    metrics = []
    difference = None
    for ordinal, (row, request, spec) in enumerate(zip(rows, requests, specs, strict=True)):
        boundary._object(row, session._OUTPUT_FIELDS + ('session',))
        is_append = ordinal in fixture.APPEND_ROWS
        pending_prefill += int(is_append and pending is not None)
        start = committed + (pending is not None) if is_append else 0
        committed, pending = session._completion(row, spec, start, reference)
        meta = row['session']
        boundary._object(meta, _FIELDS)
        if (meta['op'] != request['op'] or not boundary._integer(meta['committed'], committed, committed) or
                not native._same(meta['pending'], pending)):
            raise ValueError('invalid long session cursor or operation')
        if (not boundary._integer(meta['elapsed_ns'], 1, _MAX_NS) or
                not boundary._integer(meta['first_ns'], 1, meta['elapsed_ns'])):
            raise ValueError('invalid long session timing')
        elapsed += meta['elapsed_ns']
        if elapsed > _MAX_NS:
            raise ValueError('long session timing exceeds bound')
        if request['op'] == 'reset':
            image = retained = 0
        capture = ordinal == fixture.SAVE_ROW
        hit = ordinal in fixture.HIT_ROWS
        lookup = hit or ordinal == fixture.MISS_ROW
        if capture:
            image = 66_168_872 + 9_440 * request['cut']
            retained = meta['cache_bytes']
            if (not boundary._integer(retained, image + 1, fixture.CACHE_MIB << 20) or
                    retained - image > (32 << 10) + 4 * request['cut']):
                raise ValueError('invalid long session checkpoint charge')
        for field, expected in (('reused', request['cut'] if hit else 0),
                                ('captured_bytes', image if capture else 0),
                                ('restored_bytes', 2 * image if hit else 0),
                                ('cache_bytes', retained), ('gdn_device_bytes', 0),
                                ('gdn_d2d_bytes', 0), ('gdn_status_bytes', 0)):
            if not boundary._integer(meta[field], expected, expected):
                raise ValueError('invalid long session checkpoint evidence')
        if (meta['gdn_mode'] != 'host' or
                not boundary._integer(meta['capture_ns'], int(capture), meta['first_ns'] if capture else 0) or
                not boundary._integer(meta['restore_ns'], int(lookup), meta['first_ns'] if lookup else 0) or
                meta['capture_ns'] + meta['restore_ns'] > meta['first_ns']):
            raise ValueError('invalid long session GDN evidence')
        if ordinal in fixture.LONG_ROWS:
            answer = ' '.join(fixture._ANSWERS[fixture.LONG_ROWS.index(ordinal)])
        elif ordinal in fixture.APPEND_ROWS:
            answer = fixture._RECEIPTS[fixture.APPEND_ROWS.index(ordinal)]
        else:
            answer = fixture._SHORT[ordinal]
        correct = _normalized(row['text']) == answer
        terminal = row['finish_reason'] == 'stop' and row['stop_id'] == boundary._STOPS[1]
        if difference is None and not (correct and terminal):
            difference = dict(arm='A1', request=ordinal, field='terminal' if correct else 'answer')
        metrics.append(dict(correct=correct, terminal=terminal,
                            prompt_tokens=row['prompt_tokens'], completion_tokens=row['completion_tokens'],
                            committed=committed, pending=int(pending is not None), reused=meta['reused'],
                            captured_bytes=meta['captured_bytes'], restored_bytes=meta['restored_bytes'],
                            cache_bytes=meta['cache_bytes'], first_ns=meta['first_ns'], elapsed_ns=meta['elapsed_ns']))
    prefill = sum(row['prompt_tokens'] - row['reused'] for row in metrics) + pending_prefill
    if prefill >= fixture.MAX_PREFILL:
        raise ValueError('long session prefill budget exceeded')
    return dict(difference=difference, metrics=dict(arms={'A1': dict(rows=metrics, elapsed_ns=elapsed,
                                                                    prefill_tokens=prefill)}))
