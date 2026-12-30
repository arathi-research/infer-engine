"""Validate prompt-only expert attribution against the authenticated host panel."""

from time import monotonic_ns

import native_boundary as boundary
import native_coding as coding
import native_first_inputs as inputs
import native_gdn_oracle as gdn
import native_inputs as native
import native_payback_oracle as payback
import native_repair_oracle as repair


_SLOTS = {'A': 4096, 'B': 8192}
_WIDTH = 8
_LAYERS = 40
_ROUTES = 8 * _LAYERS
_MAX_U64 = (1 << 64) - 1
_COUNTS = ('slots', 'windows', 'calls', 'cpu_jobs', 'cpu_rows', 'gpu_rows', 'wait_calls')
_TIMES = ('run_ns', 'doorbell_ns', 'dispatch_ns', 'commit_ns', 'wait_ns', 'reset_ns')


def _profile(meta, cut, prompt_tokens, slots):
    first = meta['first']
    boundary._object(first, _COUNTS + _TIMES + ('widths',))
    if not all(boundary._integer(first[k], 0, _MAX_U64) for k in _COUNTS + _TIMES):
        raise ValueError('invalid first-prediction profile counter')
    widths = first['widths']
    if (type(widths) is not list or len(widths) != _WIDTH or
            not all(boundary._integer(n, 0, _MAX_U64) for n in widths)):
        raise ValueError('invalid first-prediction width histogram')

    # The checkpoint splits the prompt into independently chunked segments.
    # A revision miss computes both segments but must not overwrite the image.
    expected = [0] * _WIDTH
    for count in (cut - meta['reused'], prompt_tokens - cut):
        full, tail = divmod(count, _WIDTH)
        expected[-1] += full
        if tail:
            expected[tail - 1] += 1
    windows = sum(expected)
    if (first['slots'] != slots or widths != expected or first['windows'] != windows or
            first['calls'] != windows * _LAYERS):
        raise ValueError('invalid first-prediction slot or window accounting')

    jobs, cpu_rows, gpu_rows = (first[k] for k in ('cpu_jobs', 'cpu_rows', 'gpu_rows'))
    # At width w, a distinct (layer, expert) job covers at most w rows,
    # and at most eight such full jobs per layer can fit in the routed rows.
    # Assigning jobs to the widest windows first bounds the maximum CPU rows.
    max_cpu_rows = 0
    left = jobs
    for width in range(_WIDTH, 0, -1):
        full_jobs = min(left, widths[width - 1] * _ROUTES)
        max_cpu_rows += width * full_jobs
        left -= full_jobs
    if (not jobs <= cpu_rows <= max_cpu_rows or
            cpu_rows + gpu_rows != (prompt_tokens - meta['reused']) * _ROUTES):
        raise ValueError('invalid first-prediction routing accounting')

    if (first['wait_calls'] != (1 if meta['op'] == 'reset' else 2) or
            first['dispatch_ns'] + first['doorbell_ns'] > first['run_ns'] or
            sum(first[k] for k in ('run_ns', 'commit_ns', 'wait_ns', 'reset_ns')) +
            meta['capture_ns'] + meta['restore_ns'] > meta['first_ns']):
        raise ValueError('invalid first-prediction wait or duration accounting')


def _profiler(arm, diagnostic):
    specs = diagnostic['specs'][arm]['requests']
    slots = _SLOTS[arm[0]]

    def first(ordinal, request, meta):
        _profile(meta, request['cut'], len(specs[ordinal]['prompt_ids']), slots)

    return first


def _read(arm, bundle, diagnostic, reference):
    return gdn._read_panel(arm, bundle, diagnostic, reference, device=False,
                           first=_profiler(arm, diagnostic))


def _work_difference(evidence):
    # Only the same request history on the same placement is a work repeat.
    # Never require equal routes across different placements or cache histories.
    for arm, rows in evidence.items():
        if arm[1] != '2':
            continue
        control = arm[0] + '1'
        for ordinal, (a, b) in enumerate(zip(evidence[control], rows, strict=True)):
            a, b = a['session']['first'], b['session']['first']
            for field in _COUNTS + ('widths',):
                if a[field] != b[field]:
                    return dict(left=control, right=arm, control_request=ordinal, request=ordinal,
                                field='first.' + field)
    return None


def _difference(evidence):
    difference = gdn._difference(evidence)
    return difference if difference is not None else _work_difference(evidence)


def _check_host_charge(arm, metrics, captures):
    if arm != 'A1' and any(metrics[arm]['rows'][i]['cache_bytes'] != metrics['A1']['rows'][i]['cache_bytes']
                           for i in captures):
        raise ValueError('first-prediction checkpoint charge differs from host control')


def validate_grade(verdict):
    """Validate the three timed A1 grades without repeating them."""
    payback.validate_grade(verdict)


def check(diagnostic, bundles, reference, *, grade=False):
    """Check an ordered capture prefix; grade only a complete exact comparison."""
    arms = repair._inventory(bundles, grade)
    inputs.check_plan(diagnostic, reference)
    evidence, metrics = {}, {}
    for arm, bundle in bundles.items():
        evidence[arm], metrics[arm] = _read(arm, bundle, diagnostic, reference)
        _check_host_charge(arm, metrics, inputs.STARTS)
    difference = _difference(evidence)
    verdict = None
    if grade:
        if arms != native.ORDER or difference is not None or type(reference) is not coding.Reference:
            raise ValueError('first-prediction grading requires a full exact comparison and authentic tokenizer')
        verdict = repair._grade(evidence, enumerate(inputs.CASES), monotonic_ns)
        validate_grade(verdict)
    return dict(difference=difference, metrics=dict(arms=metrics), coding=verdict)
