"""Extra immutable expert storage on fixed stock routes, not a timing or arithmetic test."""
from collections import OrderedDict
from itertools import islice
from pathlib import Path

from deep256_panel import need
from deep256_route_stream import batches


BLOB = 1_703_936
_SLOTS = {mib: (mib << 20) // BLOB for mib in (0, 64, 128, 256)}


def _replay(dispatches, resident, slots, lru):
    """Replay one writer's stock CPU jobs. Only completed dispatches can fill slots."""
    saved_jobs = saved_rows = loads = evictions = 0
    if slots:
        pending = []
        for jobs in dispatches:
            for key, rows in jobs:
                if key in resident:
                    saved_jobs += 1
                    saved_rows += rows
                    if lru:
                        resident.move_to_end(key)
                else:
                    pending.append(key)
            for key in pending:
                if len(resident) == slots:
                    resident.popitem(last=False)
                    evictions += 1
                resident[key] = None
                loads += 1
            pending.clear()
    return saved_jobs, saved_rows, loads, evictions


def _summary(samples, jobs, rows):
    hits, weighted, loads, evictions = zip(*samples)
    saved_jobs, saved_rows, fills = sum(hits), sum(weighted), sum(loads)
    return dict(saved_jobs=saved_jobs, saved_rows=saved_rows,
                hit_rate=saved_jobs / jobs if jobs else None,
                saved_row_fraction=saved_rows / rows if rows else None,
                worst_writer_saved_jobs=min(hits), worst_writer_saved_rows=min(weighted),
                loads=fills, filled_bytes=fills * BLOB, evictions=sum(evictions))


def _stratum(writers, count, caches):
    samples = {arm: [] for arm in caches}
    jobs = rows = seen = 0
    for writer in writers:
        seen += 1
        dispatches = []
        for layer, group in writer:
            # Stock GPU hits neither refresh nor populate this independent cache.
            cpu = [((layer, expert), n) for expert, n, hit in group if not hit]
            if cpu:
                dispatches.append(cpu)
                jobs += len(cpu)
                rows += sum(n for _, n in cpu)
        for (mib, policy), cache in caches.items():
            samples[mib, policy].append(_replay(dispatches, cache, _SLOTS[mib], policy == 'lru'))
    need(seen == count, 'incomplete overflow cache writer roster')
    by_mib = {str(mib): dict(slots=slots) for mib, slots in _SLOTS.items()}
    for (mib, policy), values in samples.items():
        by_mib[str(mib)][policy] = _summary(values, jobs, rows)
    return dict(writers=seen, baseline_jobs=jobs, baseline_rows=rows, by_mib=by_mib)


def _passes(group):
    primary = group['by_mib']['128']
    lru = primary['lru']
    return (group['baseline_rows'] > 0 and 5 * lru['saved_rows'] >= group['baseline_rows'] and
            lru['loads'] <= lru['saved_jobs'] and lru['saved_jobs'] >= primary['fifo']['saved_jobs'])


def _evaluate(writers):
    caches = {(mib, policy): OrderedDict() for mib in _SLOTS for policy in ('lru', 'fifo')}
    stream = iter(writers)
    original = _stratum(islice(stream, 16), 16, caches)
    transfer = _stratum(stream, 6, caches)
    return dict(payload_bytes=BLOB, original=original, transfer=transfer,
                screen=_passes(original) and _passes(transfer),
                timing_established=False, arithmetic_established=False)


def study(source: Path) -> dict:
    return _evaluate(batches(source))
