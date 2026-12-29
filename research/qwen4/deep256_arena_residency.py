"""Account for observed arena charges without using serving or startup times."""
from pathlib import Path
import re

from deep256_host_mirror import BLOB, PAIRS
from deep256_panel import need

_ORDER = ('A1', 'B1', 'B2', 'A2')
_PHASES = ('bind', 'ready', 'panel_end', 'pre_stop')
_SPANS = ('before_bind', 'loading', 'panel_including_grading', 'after_panel')
_GIB = 1 << 30
_PAYLOAD = PAIRS * BLOB
_LIMITS = dict(min_available_bytes=8 * _GIB, min_gpu_free_mib=1536,
               max_worker_bytes=53 * _GIB, max_added_worker_bytes=8 * _GIB)


def _integer(record, key, *, minimum=0):
    value = record.get(key) if isinstance(record, dict) else None
    need(type(value) is int and value >= minimum, 'invalid residency field: ' + key)
    return value


def _complete(saved):
    # The reader authenticates request identity and grades; require a complete
    # warm, 22 graded writers and terminal tool before admitting any arm.
    need(isinstance(saved, dict) and isinstance(saved.get('cases'), list) and len(saved['cases']) == 22,
         'incomplete arena panel')
    for key in ('warm', 'tool'):
        row = saved.get(key)
        need(isinstance(row, dict) and row.get('name') == key, 'missing arena panel bookend')
    need(all(isinstance(row, dict) and type(row.get('verified')) is bool for row in saved['cases']),
         'incomplete arena grading')


def _worker(rows):
    need(isinstance(rows, list), 'missing worker phase records')
    phases = {}
    ticks = {span: dict(samples=0, peak_bytes=None) for span in _SPANS}
    peak = swap = 0
    for row in rows:
        need(isinstance(row, dict) and len(phases) < len(_PHASES), 'invalid worker phase coverage')
        phase = row.get('phase')
        cg = row.get('cg')
        charge = _integer(cg, 'memory.current')
        peak = max(peak, charge)
        swap = max(swap, _integer(cg, 'memory.swap.current'))
        if phase == 'tick':
            # A monitor tick can land before the explicit bind record. The
            # monitor is joined before pre_stop, so no ticks may follow it.
            span = ticks[_SPANS[len(phases)]]
            span['peak_bytes'] = max(span['peak_bytes'] or 0, charge)
            span['samples'] += 1
        else:
            need(phase == _PHASES[len(phases)], 'missing or misordered worker phase')
            phases[phase] = charge
    need(tuple(phases) == _PHASES, 'incomplete worker phase coverage')
    return dict(boundary_bytes=phases, tick_coverage=ticks, worker_samples=len(rows),
                worker_peak_bytes=peak, worker_swap_bytes=swap)


def _arm(record, *, candidate):
    need(isinstance(record, dict), 'missing residency audit')
    worker = _worker(record.get('worker'))
    resources = record.get('resources')
    samples = _integer(resources, 'samples', minimum=1)
    resource_peak = _integer(resources, 'peak_bytes', minimum=1)
    available = _integer(resources, 'available_bytes')
    gpu_free = _integer(resources, 'gpu_free_mib')
    # Independent streams can see different spikes, including at a bookend.
    peak = max(worker['worker_peak_bytes'], resource_peak)
    native = record.get('native')
    slots = _integer(native, 'expert_slots')
    backing = _integer(native, 'backing_bytes')
    matched = native.get('matched')
    rounded = native.get('backing_bytes_rounded', False)
    need(type(matched) is bool and type(rounded) is bool, 'invalid native backing audit')
    error = backing - _PAYLOAD
    # The native witness rounds to hundredths of a GiB, then to integer bytes.
    full_backing = candidate and matched and (abs(error) <= (_GIB + 199) // 200 if rounded else error == 0)
    native_ok = matched and 0 < slots < PAIRS and (full_backing if candidate else backing > 0)
    headroom = (available >= _LIMITS['min_available_bytes'] and gpu_free >= _LIMITS['min_gpu_free_mib']
                and peak <= _LIMITS['max_worker_bytes'] and worker['worker_swap_bytes'] == 0)
    return dict(worker, resource_samples=samples, resource_peak_bytes=resource_peak,
                peak_bytes=peak, available_bytes=available, gpu_free_mib=gpu_free,
                expert_slots=slots, reported_backing_bytes=backing, backing_bytes_rounded=rounded,
                full_payload_delta_bytes=error, full_backing=full_backing,
                native_ok=native_ok, headroom_ok=headroom)


def _compare(candidate, control):
    ready = candidate['boundary_bytes']['ready'] - control['boundary_bytes']['ready']
    peak = candidate['peak_bytes'] - control['peak_bytes']
    slot_delta = candidate['expert_slots'] - control['expert_slots']
    charge_ok = max(ready, peak) <= _LIMITS['max_added_worker_bytes']
    return dict(ready_delta_bytes=ready, peak_delta_bytes=peak,
                slot_delta=slot_delta, gpu_expert_payload_delta_bytes=slot_delta*BLOB,
                backing_delta_bytes=candidate['reported_backing_bytes'] - control['reported_backing_bytes'],
                available_delta_bytes=candidate['available_bytes'] - control['available_bytes'],
                gpu_free_delta_mib=candidate['gpu_free_mib'] - control['gpu_free_mib'],
                same_slots=slot_delta == 0, charge_ok=charge_ok,
                screen=(slot_delta == 0 and charge_ok and candidate['native_ok'] and control['native_ok']
                        and candidate['headroom_ok'] and control['headroom_ok']))


def _score(arms, audits, evidence):
    need(isinstance(evidence, str) and re.fullmatch(r'[0-9a-f]{64}', evidence), 'invalid arena evidence hash')
    need(isinstance(arms, dict) and isinstance(audits, dict) and set(arms) == set(audits) == set(_ORDER),
         'incomplete residency bracket')
    observed = {}
    for label in _ORDER:
        _complete(arms[label])
        observed[label] = _arm(audits[label], candidate=label.startswith('B'))
    comparisons = {b: {a: _compare(observed[b], observed[a]) for a in ('A1', 'A2')} for b in ('B1', 'B2')}
    return dict(evidence_sha256=evidence, analytic_full_payload_bytes=_PAYLOAD, limits=dict(_LIMITS),
                arms=observed, comparisons=comparisons,
                accounting=dict(worker='memory.current includes charged file pages; file charges were not '
                                       'separately sampled, and this is neither RSS nor locked bytes',
                                peak='maximum observed across worker and resource streams; not an unsampled high-water mark',
                                backing='native loader report, not a cgroup measurement or a file-cache credit',
                                slots='signed change in GPU expert payload, not a change in total device allocations',
                                headroom='whole-host MemAvailable and device free-memory minima, not worker charges'),
                screen=all(pair['screen'] for controls in comparisons.values() for pair in controls.values()))


def study(source: Path) -> dict:
    from deep256_dual_inputs import arena

    arms, audits, _, evidence = arena(source, workers=True)
    return _score(arms, audits, evidence)
