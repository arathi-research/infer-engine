"""CPU-only FP16 expansion byte model on fixed #49 jobs, not an arithmetic or timing test."""
from pathlib import Path

from deep256_panel import need
from deep256_route_stream import batches


TRIPLE = 3 * 2048 * 512 * 2
_SLOTS = {str(mib): (mib << 20) // TRIPLE for mib in (64, 256, 1024)}
_SLOTS['unbounded'] = None


class _Stack:
    """Fenwick tree with one mark per distinct CPU key, at its latest job position."""

    def __init__(self, jobs):
        self.tree = [0] * (jobs + 1)
        self.last = {}
        self.position = 0

    def _add(self, i, delta):
        while i < len(self.tree):
            self.tree[i] += delta
            i += i & -i

    def touch(self, key):
        previous = self.last.get(key)
        distance = None
        if previous is not None:
            # Count distinct keys strictly more recent than this one, not intervening rows.
            distance = len(self.last)
            i = previous
            while i:
                distance -= self.tree[i]
                i &= i - 1
            self._add(previous, -1)
        self.position += 1
        self.last[key] = self.position
        self._add(self.position, 1)
        return previous, distance


def _arm(repeats, slots, jobs, rows):
    within_jobs = within_rows = across_jobs = across_rows = 0
    for distance, weight, same_writer in repeats:
        if slots is not None and distance >= slots:
            continue
        if same_writer:
            within_jobs += 1
            within_rows += weight
        else:
            across_jobs += 1
            across_rows += weight
    covered_jobs = within_jobs + across_jobs
    covered_rows = within_rows + across_rows
    fills = jobs - covered_jobs
    return dict(slots=slots, covered_jobs=covered_jobs, covered_rows=covered_rows,
                row_coverage=covered_rows / rows if rows else None,
                within_writer_jobs=within_jobs, within_writer_rows=within_rows,
                across_writer_jobs=across_jobs, across_writer_rows=across_rows,
                fills=fills, fill_bytes=fills * TRIPLE, avoided_expansion_bytes=covered_jobs * TRIPLE)


def _stratum(writers, stack):
    repeats = []
    jobs = rows = cold_rows = 0
    for writer in writers:
        start = stack.position
        for layer, expert, weight in writer:
            jobs += 1
            rows += weight
            previous, distance = stack.touch((layer, expert))
            if previous is None:
                cold_rows += weight
            else:
                repeats.append((distance, weight, previous > start))
    cold = jobs - len(repeats)
    distances = sorted(d for d, _, _ in repeats)
    by_mib = {name: _arm(repeats, slots, jobs, rows) for name, slots in _SLOTS.items()}
    primary = by_mib['256']
    return dict(writers=len(writers), cpu_jobs=jobs, cpu_rows=rows, no_cache_expansion_bytes=jobs * TRIPLE,
                first_touch_jobs=cold, first_touch_rows=cold_rows, first_touch_bytes=cold * TRIPLE,
                reuse_distance_p50=distances[(len(distances)-1)//2] if distances else None,
                reuse_distance_p95=distances[(95*len(distances)-1)//100] if distances else None,
                by_mib=by_mib, screen=(rows > 0 and 4 * primary['covered_rows'] >= rows and
                                      primary['avoided_expansion_bytes'] >= primary['fill_bytes']))


def _evaluate(writers):
    # Exhaust and validate the trace, retaining only CPU jobs in physical group order.
    cpu = [tuple((layer, expert, rows) for layer, jobs in batch for expert, rows, hit in jobs if not hit)
           for batch in writers]
    need(len(cpu) == 22, 'incomplete expansion writer roster')
    stack = _Stack(sum(map(len, cpu)))
    original = _stratum(cpu[:16], stack)
    transfer = _stratum(cpu[16:], stack)
    return dict(triple_bytes=TRIPLE, original=original, transfer=transfer,
                screen=original['screen'] and transfer['screen'])


def study(source: Path) -> dict:
    return _evaluate(batches(source))
