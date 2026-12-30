"""Validate verified host/device checkpoints without granting grading authority."""

from time import monotonic_ns

import deep256_campaign_guard as guard
import native_boundary as boundary
import native_coding as coding
import native_gdn_inputs as inputs
import native_inputs as native
import native_payback_oracle as payback
import native_repair_oracle as repair
import native_session_oracle as session


_GDN_PAYLOAD = 65_863_680
_GDN_CHARGE = 65_994_756
# Conservative room for host image/store bookkeeping and scope strings, in
# addition to the int32 prefix tokens charged by PrefixStore.
_MAX_FIXED_OVERHEAD = 32 << 10
_REVISION_MISS = 11
_FIELDS = ('gdn_mode', 'capture_ns', 'restore_ns', 'gdn_device_bytes', 'gdn_d2d_bytes', 'gdn_status_bytes')
_OUTPUT_SHA = 'b21d03a1e69e4a00be25b07dc90b3ec574df0c07c1cc27d6babe40e419a988d1'


def _read(arm, bundle, diagnostic, reference):
    return _read_panel(arm, bundle, diagnostic, reference, device=arm[0] == 'B')


def _capture_charge(entries, key, total, image, cut, allocation):
    # cache_bytes is the whole store, not the last image. The measured
    # panels fit without eviction. A fenced re-save replaces an equal key.
    previous = entries.get(key)
    amount = total - (sum(entries.values()) - (previous or 0))
    if (not 0 < amount - image - allocation <= _MAX_FIXED_OVERHEAD + 4 * cut or
            previous is not None and previous != amount):
        raise ValueError('invalid GDN checkpoint retained charge')
    entries[key] = amount


def _read_panel(arm, bundle, diagnostic, reference, *, device, first=None,
                captures=inputs.STARTS, hits=payback._HITS, revision_miss=_REVISION_MISS,
                control=payback._control, output_fields=(), entry_key=None):
    mode = 'device' if device else 'host'
    allocation = _GDN_CHARGE if device else 0
    image = retained = 0
    entries = {}

    def cache(ordinal, request, meta):
        nonlocal image, retained
        cut = request['cut']
        if request['op'] == 'reset':
            image = retained = 0
            entries.clear()
        capture = ordinal in captures
        hit = ordinal in hits
        lookup = hit or ordinal == revision_miss
        if capture:
            image = 66_168_872 + 9_440 * cut - (_GDN_PAYLOAD if device else 0)
            retained = meta['cache_bytes']
            key = entry_key(ordinal) if entry_key is not None else ordinal
            _capture_charge(entries, key, retained, image, cut, allocation)
        if (meta['reused'] != (cut if hit else 0) or
                meta['captured_bytes'] != (image if capture else 0) or
                meta['restored_bytes'] != (2 * image if hit else 0) or meta['cache_bytes'] != retained):
            raise ValueError('invalid GDN checkpoint capture, scope hit, transfer size or retention')
        if meta['gdn_mode'] != mode:
            raise ValueError('invalid GDN checkpoint mode')
        for field, expected in (
                ('gdn_device_bytes', allocation if retained else 0),
                ('gdn_d2d_bytes', _GDN_PAYLOAD if device and (capture or hit) else 0),
                ('gdn_status_bytes', (4 if capture else 8 if hit else 0) if device else 0)):
            if not boundary._integer(meta[field], expected, expected):
                raise ValueError('invalid GDN allocation, D2D transfer or status bytes')
        first_ns = meta['first_ns']
        if (not boundary._integer(meta['capture_ns'], int(capture), first_ns if capture else 0) or
                not boundary._integer(meta['restore_ns'], int(lookup), first_ns if lookup else 0) or
                meta['capture_ns'] + meta['restore_ns'] > first_ns):
            raise ValueError('invalid GDN checkpoint duration')
        if first is not None:
            first(ordinal, request, meta)

    extra_fields = _FIELDS if first is None else _FIELDS + ('first',)
    return session._read_panel(arm, bundle, diagnostic, reference, continuations=(),
                               control=control, cache=cache, extra_fields=extra_fields, output_fields=output_fields)


def _output_difference(evidence, output_sha):
    # Every arm has identical output and cursor fields at each ordinal, so one
    # digest suffices. Do not retain or disclose the reference answer contents.
    arm = next(iter(evidence))
    output = [dict({key: row[key] for key in session._OUTPUT_FIELDS},
                   committed=row['session']['committed'], pending=row['session']['pending'])
              for row in evidence[arm]]
    if guard.digest(output) != output_sha:
        return dict(left='reference', right=arm, field='output_digest')
    return None


def _difference(evidence):
    difference = session._compare_rows(evidence, inputs.NROWS, payback._REPEATED)
    return difference if difference is not None else _output_difference(evidence, _OUTPUT_SHA)


def validate_grade(verdict):
    """Validate the three named, timed checks without repeating any grade."""
    payback.validate_grade(verdict)


def check(diagnostic, bundles, reference, *, grade=False):
    """Validate an ordered capture prefix; grade only a complete equal panel."""
    arms = repair._inventory(bundles, grade)
    inputs.check_plan(diagnostic, reference)
    evidence, metrics = {}, {}
    for arm, bundle in bundles.items():
        evidence[arm], metrics[arm] = _read(arm, bundle, diagnostic, reference)
        if arm != 'A1':
            delta = _GDN_CHARGE - _GDN_PAYLOAD if arm[0] == 'B' else 0
            if any(metrics[arm]['rows'][i]['cache_bytes'] != metrics['A1']['rows'][i]['cache_bytes'] + delta
                   for i in inputs.STARTS):
                raise ValueError('GDN checkpoint combined charge differs from host control')
    difference = _difference(evidence)
    verdict = None
    if grade:
        if arms != native.ORDER or difference is not None or type(reference) is not coding.Reference:
            raise ValueError('GDN grading requires a full exact comparison and authentic tokenizer')
        verdict = repair._grade(evidence, enumerate(inputs.CASES), monotonic_ns)
        validate_grade(verdict)
    return dict(difference=difference, metrics=dict(arms=metrics), coding=verdict)
