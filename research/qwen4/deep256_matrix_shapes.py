"""Physical expert multiplicities from the sealed #37 device/host split. No prompt or expert IDs in schedules."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random

import deep256_coding_routes as routes
import deep256_campaign_guard as guard
from deep256_panel import need
import deep256_route_boundaries as bounds

SAMPLES = 128
SEED = 173


class Groups:
    def __init__(self):
        self.count = self.entries = 0
        self.gpu = []
        self.cpu = []
        self.cpu_widths = Counter()
        self.gpu_widths = Counter()
        self.tiles = Counter()
        self.caps = Counter()
        self.rejected = 0
        self._active = [bytearray(), bytearray()]

    def record(self, layer, expert, rows, hit, first):
        if first:
            self.finish()
        need(hit in (0, 1) and 1 <= rows <= 6, 'unrepresentable physical group')
        self._active[hit].append(rows)

    def finish(self):
        cpu, gpu = self._active
        if not (cpu or gpu):
            return
        cap = sum(cpu)+sum(gpu)
        need(cap in range(8, 49, 8) and len(cpu) <= 6 and max(max(cpu, default=0), max(gpu, default=0)) <= cap//8,
             'invalid physical fanout')
        self.count += 1
        self.entries += cap
        self.caps[cap] += 1
        if cpu:
            self.cpu.append(bytes(cpu))
            self.cpu_widths.update(cpu)
        self.gpu_widths.update(gpu)
        for n in gpu:
            # Both mode-8 stages process a group's rows four at a time.
            self.tiles[min(4, n)] += 1
            if n > 4:
                self.tiles[n-4] += 1
        if gpu and ((sum(gpu)+7)//8)*8 == cap:
            self.gpu.append(bytes(gpu))
        else:
            self.rejected += 1
        gpu.clear()
        cpu.clear()

    def writer(self, stream, receipt):
        before = self.count, self.entries, len(self.cpu)
        windows, width = bounds._shape(receipt)
        report = bounds._region(stream, windows, (1,), on_entry=self.record)
        self.finish()
        need(self.count-before[0] == report['layer_windows'] and self.entries-before[1] == width*320 and
             len(self.cpu)-before[2] == report['layer_windows']-report['miss_histogram'].get('0', 0),
             'lost physical dispatch')

    def summary(self):
        return dict(groups=self.count, rows=self.entries, cpu_active=len(self.cpu), caps=dict(self.caps),
                    gpu_excluded=self.rejected, cpu_jobs=dict(self.cpu_widths), gpu_jobs=dict(self.gpu_widths),
                    gpu_four_row_tiles=dict(self.tiles), cpu_rows=sum(k*v for k, v in self.cpu_widths.items()),
                    gpu_rows=sum(k*v for k, v in self.gpu_widths.items()))


def _sample(parts, device):
    # Allocate in proportion to active groups, not tokens or total requests.
    a, b = [getattr(p, device) for p in parts]
    need(a and b and len(a)+len(b) >= SAMPLES, 'insufficient representative groups')
    n = round(SAMPLES * len(a)/(len(a)+len(b)))
    need(0 < n < SAMPLES, 'unrepresented stratum')
    rng = random.Random(SEED)
    selected = [rows[i] for rows, size in ((a, n), (b, SAMPLES-n))
                for i in sorted(rng.sample(range(len(rows)), size))]
    need(any(1 in row for row in selected), 'missing singleton work')
    payload = f'MIX1 {SAMPLES}\n' + ''.join(f'{len(row)} '+ ' '.join(map(str, row))+'\n' for row in selected)
    raw = payload.encode('ascii')
    return raw, dict(sha256=hashlib.sha256(raw).hexdigest(), strata=[n, SAMPLES-n],
                     widths=dict(Counter(w for row in selected for w in row)),
                     caps=dict(Counter(((sum(row)+7)//8)*8 for row in selected)) if device == 'gpu' else None)


def census(capture):
    parts = [Groups(), Groups()]
    with routes.source(capture) as (stream, panel, original):
        stream.seek(original['writer_range']['start'])
        for i, row in enumerate(panel['cases']):
            parts[int(i >= 16)].writer(stream, row)
            bounds._cut(stream, panel['route_offsets'][i+2])
        need(len(panel['cases']) == 22 and stream.tell() == original['writer_range']['end'] and
             original['placement']['offloaded'] == 0, 'unmatched coding roster')
        control = original['replay']['policies']['cpu_only']
    strata = [p.summary() for p in parts]
    totals = {key: sum(part[key] for part in strata) for key in ('groups', 'rows', 'cpu_rows', 'gpu_rows', 'cpu_active')}
    need(totals == dict(groups=44840, rows=1910720, cpu_rows=8157, gpu_rows=1902563, cpu_active=5841) and
         sum(p.cpu_widths.total() for p in parts) == control['distinct']['cpu'] == 7110 and
         sum(p.gpu_widths.total() for p in parts) == control['distinct']['resident'] == 1245484-7110 and
         all(p.entries == sum(k*v for k, v in (p.cpu_widths+p.gpu_widths).items()) for p in parts),
         'unmatched native control')
    fixtures = {name: _sample(parts, name) for name in ('cpu', 'gpu')}
    report = dict(source_sha256=routes.NATIVE, totals=totals, strata=strata,
                  samples={key: item[1] for key, item in fixtures.items()}, seed=SEED, host_planned=True)
    return report, {key: item[0] for key, item in fixtures.items()}


def write(path, raw):
    with path.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        os.fchmod(f.fileno(), 0o400)


def freeze(run, capture):
    root = Path(os.environ['INFER_DATA_DIR'])/'qwen4-trial/optimization'
    guard.private(capture, root, 37)
    guard.private(run, root, 51)
    report, fixtures = census(capture)
    for key, raw in fixtures.items():
        write(run/(key+'.mix'), raw)
    write(run/'shapes.json', (json.dumps(report, sort_keys=True, separators=(',', ':'))+'\n').encode())
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('capture', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(freeze(args.run, args.capture), sort_keys=True))
