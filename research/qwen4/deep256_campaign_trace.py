"""One stock-device-plan witness. Only the private trace arm may run the instrumented executable."""
from functools import partial
import hashlib
import os
from pathlib import Path
import re

import deep256_campaign as campaign
import deep256_campaign_capture as capture
import deep256_campaign_down as down
import deep256_campaign_exposure as exposure
import deep256_campaign_guard as guard
import deep256_campaign_placement as placement
from deep256_campaign_profile import Profile
from deep256_panel import need
import deep256_route_boundaries as bounds

ARM = 'trace'
EVENTS = capture.DUMP + '.events'
MAX_EVENTS = 128 << 20
HERE = Path(__file__).resolve().parent
PIN = HERE/'deep256_adaptive_trace.sha256'


def trial(stock, run):
    return dict(stock, exe=str(run/guard.TRACE/'strata'))


def _build(run):
    stage = run/guard.TRACE
    guard.owned(stage, mode=0o700, directory=True)
    binary, source, path = stage/'strata', stage/'generate.cpp', stage/'build.json'
    guard.owned(binary, mode=0o500)
    guard.owned(source, mode=0o400)
    need(guard.owned(path, mode=0o400).st_size <= 4 << 20, 'oversized trace build')
    raw = path.read_bytes()
    manifest = down._json(raw)
    pin = PIN.read_text().strip()
    outputs = manifest['outputs']
    need(re.fullmatch('[0-9a-f]{64}', pin) and pin != down.PINS['helpfix'] and
         manifest['protocol'] == 1 and manifest['track'] == guard.TRACE and
         manifest['engine_sha256'] == down.PINS['helpfix'] and manifest['linked_sha256'] == [pin, pin] and
         outputs.keys() == {str(binary), str(source)} and outputs[str(binary)]['sha256'] == pin and
         outputs[str(binary)]['realpath'] == str(binary) and outputs[str(source)]['realpath'] == str(source),
         'unapproved trace build')
    return manifest, hashlib.sha256(raw).hexdigest(), pin


def native_inputs(run):
    manifest, _, _ = _build(run)
    return [PIN, *map(Path, manifest['inputs'])]


def recipe(stock, run):
    base = capture.prepare(stock, run, guard.CAPTURE)
    args = stock['args']
    need(args.count('--resident-experts') == args.count('--expert-profile') == 1 and
         args.count('--prefill') == 1 and args[args.index('--prefill')+1] == 'auto', 'wrong trace placement')
    _, manifest, binary = _build(run)
    cfg = trial(stock, run)
    env = dict(STRATA_ROUTE_DUMP=str(run/'comparison'/ARM/capture.DUMP), STRATA_ADAPT_CHECKRES='1')
    return dict(base, trial=cfg, trial_binary=binary, build_sha256=manifest, order=[ARM], env={ARM: env},
                command=Profile.SOLO.argv(cfg), primary='verifier_visibility', max_events=MAX_EVENTS)


def prepare(stock, run, track):
    need(track == guard.TRACE, 'unregistered native trace')
    manifest, _, _ = _build(run)
    required = [HERE/name for name in ('deep256_adaptive_trace.patch', 'deep256_adaptive_trace.hpp',
                                       'deep256_native_build.py')]
    need(all(str(p) in manifest['inputs'] for p in required) and
         manifest['inputs'][stock['exe']]['sha256'] == down.PINS['helpfix'], 'incomplete trace dependencies')
    down.verify_build(manifest)
    return recipe(stock, run)


def verify(plan):
    run = Path(plan['run'])
    stock = plan['cfg']
    spec = plan['spec']
    frozen = plan['inputs']
    manifest, sha, pin = _build(run)
    binary = Path(plan['trial']['exe'])
    need(plan['track'] == guard.TRACE and plan['profile'] == 'SOLO' and
         plan['binary'] == down.PINS['helpfix'] == frozen[stock['exe']]['sha'] and
         plan['trial'] == spec['trial'] == trial(stock, run) and
         spec['trial_binary'] == pin == frozen[str(binary)]['sha'] == down._digest(binary) and
         spec['build_sha256'] == sha == frozen[str(binary.parent/'build.json')]['sha'] and
         all(frozen[p]['sha'] == info['sha256'] for p, info in manifest['inputs'].items()) and
         all(frozen[p]['sha'] == info['sha256'] == down._digest(Path(p)) for p, info in manifest['outputs'].items()
             if p != str(binary)), 'trace identity changed')


def arm_digest(plan, label, cfg):
    run = Path(plan['run'])
    expected = recipe(plan['cfg'], run)
    need(label == ARM and plan['track'] == guard.TRACE and plan['binary'] == down.PINS['helpfix'] and
         plan['spec'] == dict(expected, parent=plan['spec']['parent']) and plan['trial'] == expected['trial'] and
         cfg == dict(expected['trial'], extra_env=expected['env'][ARM]), 'wrong trace worker or environment')
    return expected['trial_binary']


def _position(path, identity=None):
    st = guard.owned(path, mode=0o600)
    key = [st.st_dev, st.st_ino]
    need(0 < st.st_size <= MAX_EVENTS and (identity is None or identity == key), 'changed trace stream')
    return key, st.st_size


def _measure(chat, budget, emit, slots, abort, *, folder, fixtures, manifest):
    events = folder/EVENTS
    identity, initial = _position(events)
    offsets = [initial]

    def record(row):
        _, size = _position(events, identity)
        need(size > offsets[-1], 'no new native trace evidence')
        offsets.append(size)
        emit(row)

    saved = capture._measure(chat, budget, record, slots, abort, path=folder/capture.DUMP,
                             fixtures=fixtures, manifest=manifest)
    return dict(saved, event_offsets=offsets, event_identity=identity)


def _seal(folder, saved):
    receipt = capture._seal(folder/capture.DUMP, saved)
    path = folder/EVENTS
    identity, size = _position(path, saved['event_identity'])
    need(size == saved['event_offsets'][-1] and receipt['dump_bytes'] == saved['route_offsets'][-1],
         'unattributed native tail')
    with path.open('rb') as stream:
        st = os.fstat(stream.fileno())
        need([st.st_dev, st.st_ino] == identity and st.st_size == size, 'trace replaced at release')
        os.fchmod(stream.fileno(), 0o400)
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(receipt, events_bytes=size, events_sha256=sha)


def execute(window, fixtures, validate):
    from deep256_host import save

    def witness(win):
        plan = win.plan
        need(campaign.manifest(fixtures) == plan['cases'], 'trace roster changed')
        folder = win.work/ARM
        cfg = dict(plan['trial'], extra_env=plan['spec']['env'][ARM])
        measure = partial(_measure, folder=folder, fixtures=fixtures, manifest=plan['cases'])
        saved = win.arm(ARM, cfg, measure, validate)
        receipt = _seal(folder, saved)
        save(folder/'trace.json', receipt)
        return receipt

    return window.execute(witness)


def _events(stream, offsets, rows, counters):
    """Check every flushed boundary against independent request counts; replay decides slot ownership."""
    need(len(offsets) == 25 and all(type(x) is int for x in offsets) and
         all(a < b for a, b in zip([0, *offsets], offsets)), 'invalid trace boundaries')

    def record(limit=8192):
        raw = stream.readline(limit+1)
        need(0 < len(raw) <= limit and raw.endswith(b'\n') and not raw.startswith(b'ERROR'),
             'incomplete or failed native trace')
        return raw[:-1].split(b' ')

    init = record()
    need(init[:-1] == b'INIT 1 40 256 9400 2 4 1060320051 1069547520 96'.split() and
         init[-1].isdigit(), 'unsupported trace settings')
    for tag in (b'SLOTS', b'RAM', b'PIN', b'USAGE'):
        values = record(128 << 10)
        need(len(values) == 10241 and values[0] == tag, 'missing initial map')
    seq = rounds = swaps = snapshots = applied = drains = 0
    for i, cut in enumerate(offsets):
        if i:
            need(record() == [b'REQUEST', str(i-1).encode()], 'missing trace request')
        before = seq
        decoded = width = 0
        ended = False
        while stream.tell() < cut:
            fields = record()
            tag, *args = fields
            need(not ended and all(a.isdigit() and len(a) <= 20 for a in args), 'malformed native event')
            args = list(map(int, args))
            if tag == b'PRE':
                need(len(args) == 2 and args[0] == seq, 'lost verifier launch')
                seq += 1
            elif tag == b'DEC':
                rounds += 1
                need(i and len(args) == 2 and args[0] == rounds and args[1] in bounds._STARTUP, 'wrong decode round')
                decoded += 1
                width += args[1]
            elif tag == b'ROUND':
                need(i and len(args) == 4 and args[0] == rounds and 0 <= args[3] <= args[2] <= 96,
                     'invalid native selection')
                snapshots += 1
                kept = 0
                for _ in range(args[2]):
                    swap = record()
                    need(len(swap) == 6 and swap[0] == b'SWAP' and swap[-1] in (b'0', b'1', b'2'),
                         'missing staged swap')
                    kept += swap[-1] != b'0'
                need(kept == args[3], 'unmatched trimmed swaps')
                swaps += kept
            elif tag == b'DRAIN':
                need(i and not args, 'invalid forced drain')
                drains += 1
            elif tag == b'APPLY':
                need(i and len(args) == 3 and args[0] in (0, 1) and 0 < args[2] <= 96, 'invalid native apply')
                applied += args[2]
            elif tag == b'END':
                need(i and len(args) == 5 and args[0] == i-1 and tuple(args[1:4]) == counters[i-1] and
                     args[4] == swaps-applied, 'unmatched native request end')
                ended = True
            else:
                need(False, 'unsupported native trace event')
        prompt = len(bounds._STARTUP) if not i else len(bounds._warm_prompt(rows[0])) if i == 1 else 0
        need(stream.tell() == cut and seq-before == prompt+decoded and
             (not i or ended and (decoded, width) == bounds._shape(rows[i-1])), 'wrong verifier boundary')
    need(not stream.read(1) and snapshots and swaps and applied and drains == 24, 'incomplete native timeline')
    return dict(launches=seq, rounds=rounds, snapshots=snapshots, swaps=swaps, applied=applied, drains=drains)


def reduce(folder, saved, receipt, rows, log):
    exposure.audit('S', log, rows)
    writers = []
    observed = placement.observe(log, rows, gpu_misses=False, routes_per_row=320, writer_counters=writers)
    need(observed['expert_slots'] == 9400 and observed['pool_workers'] == 13 and not observed['offloaded'],
         'different stock placement')
    counters = [placement.decode_counts(s) for s in placement._lines(log, rows)
                if s.startswith('strata serve: decode expert cache hit rate')]
    need(len(counters) == len(rows) == 24 and len(writers) == 22 and
         guard.digest(saved) == receipt['panel_sha256'] and receipt['passed'] is False, 'wrong trace receipts')
    for name, key, limit in ((capture.DUMP, 'dump', capture.MAX_BYTES), (EVENTS, 'events', MAX_EVENTS)):
        path = folder/name
        size = guard.owned(path, mode=0o400).st_size
        need(0 < size == receipt[key+'_bytes'] <= limit and down._digest(path) == receipt[key+'_sha256'],
             'changed native stream')
    with (folder/EVENTS).open('rb') as stream:
        timeline = _events(stream, saved['event_offsets'], rows, counters)
    with (folder/capture.DUMP).open('rb') as stream:
        _, _, reports = bounds.split(stream, rows, saved['route_offsets'], log, flushed=True)
    work = []
    for i, (report, counts) in enumerate(zip(reports, counters, strict=True)):
        cpu = report['policies']['cpu_only']
        hits, lookups, offloaded = counts
        need(offloaded == 0 and hits == cpu['entries']['resident'] and
             lookups == sum(cpu['entries'].values()), 'unmatched decode exposure')
        if 1 <= i <= 22:
            need(writers[i-1] == dict(hits=hits, misses=lookups-hits), 'wrong writer work')
        groups = report['layer_windows']
        work.append(dict(groups=groups, jobs=sum(cpu['distinct'].values()),
                         cpu_groups=groups-report['miss_histogram'].get('0', 0),
                         cpu_jobs=cpu['distinct']['cpu'], cpu_rows=lookups-hits, rows=lookups))
    return dict(timeline=timeline, requests=work, writers={k: sum(w[k] for w in work[1:-1]) for k in work[0]},
                dump_sha256=receipt['dump_sha256'], events_sha256=receipt['events_sha256'], offloads=0)
