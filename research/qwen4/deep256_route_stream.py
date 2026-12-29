"""Stream the ordered writer dispatches of the device-planned public 49 trace."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path

import deep256_campaign as campaign
import deep256_campaign_guard as guard
import deep256_campaign_trace as trace
from deep256_panel import Invalid, _json, need
import deep256_route_boundaries as bounds


SHA256 = {
    'routes.dump': '4e3a3d23c36d3730da4f9b29a14cec44f1c25bd80ff66682e7768fa13b8ef1c9',
    'panel.json': '28d83e7ea048f4c0e071d8cf014cd881a77fb5641f87ecb891cbdc8abc40be0c',
    'routes.dump.events': '7234e9d9de39a5d3be9d6d57161ea7f278039d54878ecb78570d5d0d63284cad',
    'trace.json': 'ec57507f20a6689ad7a3c2e02ea8334e8ae2245b70cf3df7a4cd5525baf98f84',
}
# Public 49 physical groups, distinct jobs, weighted rows and CPU-active groups;
# public 50 CPU jobs and weighted rows, independently for writers 1–16 and 17–22.
_TOTALS = (43640, 1224706, 1886080, 5442)
_CPU = ((5847, 6775), (778, 815))


def _receipt(path):
    with path.open('rb') as stream:
        raw = stream.read(1 << 20)
    need(hashlib.sha256(raw).hexdigest() == SHA256[path.name], 'changed trace receipt')
    return _json(raw)


@contextmanager
def _stream(path, size):
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        need(before.st_size == size and hashlib.file_digest(stream, 'sha256').hexdigest() == SHA256[path.name],
             'changed trace stream')
        stream.seek(0)
        yield stream
        need(os.fstat(stream.fileno()).st_ctime_ns == before.st_ctime_ns, 'trace changed during replay')


def _request(stream, row, writer):
    windows, width = bounds._shape(row)
    groups, jobs = [], []
    current = None

    def record(layer, expert, rows, hit, first):
        nonlocal current
        need(hit in (0, 1), 'unsupported writer hit flag')
        # A split width-12 window starts two groups per layer, A then B.
        if first:
            if jobs:
                groups.append((current, tuple(jobs)))
                jobs.clear()
            current = layer
        jobs.append((expert, rows, bool(hit)))

    report = bounds._region(stream, windows, (1,), on_entry=record if writer else None)
    need(sum(int(w)*n for w, n in report['widths'].items()) == width, 'wrong request width')
    if writer:
        groups.append((current, tuple(jobs)))
        need(len(groups) == report['layer_windows'] == bounds.LAYERS*(windows + report['widths'].get('12', 0)),
             'unmatched physical layers')
    return tuple(groups), report


def batches(source: Path):
    """Yield one tuple of (layer, ((expert, rows, hit), ...)) per writer. Exhaust to validate."""
    folder = source/'comparison'/trace.ARM
    try:
        panel = _receipt(folder/'panel.json')
        receipt = _receipt(folder/'trace.json')
        offsets = panel['route_offsets']
        rows = [panel['warm'], *panel['cases'], panel['tool']]
        need(len(rows) == 24 and [row['name'] for row in rows] == ['warm', *(t.name for t in campaign.tasks()), 'tool']
             and all(row['cached'] == 0 for row in rows), 'wrong trace request roster')
        need(receipt['panel_sha256'] == guard.digest(panel) and receipt['passed'] is False and
             receipt['dump_sha256'] == SHA256[trace.capture.DUMP] and receipt['events_sha256'] == SHA256[trace.EVENTS]
             and len(offsets) == 25 and offsets[-1] == receipt['dump_bytes'] and
             panel['event_offsets'][-1] == receipt['events_bytes'], 'unmatched trace receipts')
        with _stream(folder/trace.capture.DUMP, receipt['dump_bytes']) as routes, \
             _stream(folder/trace.EVENTS, receipt['events_bytes']) as events:
            bounds._region(routes, len(bounds._STARTUP), bounds._STARTUP)
            need(routes.tell() == offsets[0], 'wrong startup cut')
            prompt = bounds._warm_prompt(rows[0])
            bounds._region(routes, len(prompt), prompt)
            counters = []
            groups = jobs = entries = active = cpu_jobs = cpu_rows = 0
            for i, row in enumerate(rows):
                writer = 1 <= i <= 22
                batch, report = _request(routes, row, writer)
                need(routes.tell() == offsets[i+1], 'wrong flushed request cut')
                control = report['policies']['cpu_only']
                weighted = control['entries']
                counters.append((weighted['resident'], sum(weighted.values()), 0))
                if not writer:
                    continue
                groups += len(batch)
                jobs += sum(control['distinct'].values())
                entries += counters[-1][1]
                active += len(batch) - report['miss_histogram'].get('0', 0)
                cpu_jobs += control['distinct']['cpu']
                cpu_rows += weighted['cpu']
                if i in (16, 22):
                    need((cpu_jobs, cpu_rows) == _CPU[int(i == 22)], 'unmatched writer stratum')
                    cpu_jobs = cpu_rows = 0
                yield batch
                del batch
            need((groups, jobs, entries, active) == _TOTALS, 'unmatched writer totals')
            trace._events(events, panel['event_offsets'], rows, counters)
    except OSError:
        raise Invalid('unavailable trace source') from None
