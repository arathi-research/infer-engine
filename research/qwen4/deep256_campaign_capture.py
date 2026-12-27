"""One host-planned Qwen4 route capture. No placement challenger runs live."""
from functools import partial
import hashlib
import os

import deep256_campaign as campaign
import deep256_campaign_guard as guard
import deep256_campaign_mtp as mtp
import deep256_campaign_policy as policy
from deep256_panel import need


ARM = 'capture'
DUMP = 'routes.dump'
# The writer token caps bound the number of cycles. Also bound the raw file,
# including startup, auxiliary requests and the final native stdio buffer.
MAX_BYTES = 256 << 20
BUFFER = 4096


def prepare(stock, run, track):
    need(track == guard.CAPTURE, 'unregistered route capture')
    # Use the placement arm's exact admission checks and effective command.
    base = policy.prepare(stock, run, 'expert-placement')
    env = dict(base['env']['B1'], STRATA_ROUTE_DUMP=str(run/'comparison'/ARM/DUMP))
    # Startup, serial panel, private drain, largest independent grading reserve.
    arm_s = 30 + 75 + 15 + max(base['checks']) * base['check_s']
    return dict(order=[ARM], profile=base['profile'], env={ARM: env}, command=base['command'],
                checks=base['checks'], check_s=base['check_s'], deadlines_s=base['deadlines_s'],
                retries=0, cache_prompt=False, strata_checkpoint=False, primary='extra_entry_share',
                max_bytes=MAX_BYTES, arm_s=arm_s, minimum_s=20 + arm_s)


def _position(path, identity=None):
    try:
        st = guard.owned(path, mode=0o600)
    except FileNotFoundError:
        need(False, 'missing native route stream')
    observed = [st.st_dev, st.st_ino]
    need((identity is None or observed == identity) and st.st_blksize == BUFFER and
         0 < st.st_size <= MAX_BYTES, 'missing, changed or oversized native route stream')
    return observed, st.st_size


def _measure(chat, budget, emit, slots, abort, *, path, fixtures, manifest):
    # Observe the file before issuing any prompt and on the owner thread after
    # each response. These are lower bounds, not assumed exact stdio positions.
    identity, initial = _position(path)
    offsets = [initial]

    def record(row):
        emit(row)
        _, size = _position(path, identity)
        need(size >= offsets[-1], 'route stream shrank between requests')
        offsets.append(size)

    result = mtp._measure(chat, budget, record, slots, abort, fixtures=fixtures, manifest=manifest)
    need(len(offsets) == 25, 'incomplete request boundaries')
    return dict(result, route_offsets=offsets, route_identity=identity)


def _seal(path, saved):
    # Only after win.arm has attested the end process and verified its drain.
    identity, size = _position(path, saved['route_identity'])
    need(0 <= size - saved['route_offsets'][-1] <= BUFFER, 'unattributed route tail')
    with path.open('rb') as stream:
        st = os.fstat(stream.fileno())
        need([st.st_dev, st.st_ino] == identity and st.st_size == size, 'route file replaced at release')
        os.fchmod(stream.fileno(), 0o400)
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(dump_sha256=digest, dump_bytes=size, panel_sha256=guard.digest(saved), passed=False)


def execute(window, fixtures, validate):
    from deep256_host import save

    def capture(win):
        plan = win.plan
        spec = prepare(plan['cfg'], win.run, plan['track'])
        need(plan['spec'] == dict(spec, parent=plan['spec']['parent']) and
             campaign.manifest(fixtures) == plan['cases'], 'capture plan drift')
        folder = win.work/ARM
        cfg = dict(plan['cfg'], extra_env=spec['env'][ARM])
        measure = partial(_measure, path=folder/DUMP, fixtures=fixtures, manifest=plan['cases'])
        saved = win.arm(ARM, cfg, measure, validate)
        receipt = _seal(folder/DUMP, saved)
        save(folder/'capture.json', receipt)
        return receipt

    # No parsing or policy comparison under the GPU lease. A late host warning
    # can still reject the window; keep its private evidence, never a score.
    return window.execute(capture)


def reduce(folder, saved, receipt, rows, log):
    """Run after handback. Return the exact writer range for independent replay."""
    from deep256_route_boundaries import split
    from deep256_route_exposure import analyze

    path = folder / DUMP
    st = guard.owned(path, mode=0o400)
    need(0 < st.st_size <= MAX_BYTES and st.st_size == receipt['dump_bytes'] and
         0 <= st.st_size - saved['route_offsets'][-1] <= BUFFER and
         guard.digest(saved) == receipt['panel_sha256'] and receipt['passed'] is False,
         'wrong sealed route capture')
    with path.open('rb') as stream:
        need(hashlib.file_digest(stream, 'sha256').hexdigest() == receipt['dump_sha256'],
             'route dump digest mismatch')
        stream.seek(0)
        start, end, reports = split(stream, rows, saved['route_offsets'], log)
        stream.seek(start)
        digest = hashlib.sha256()
        remaining = end - start
        while remaining:
            block = stream.read(min(remaining, 1 << 20))
            need(block, 'short writer range')
            digest.update(block)
            remaining -= len(block)
        after = os.fstat(stream.fileno())
        need(os.path.samestat(st, after) and st.st_size == after.st_size and st.st_ctime_ns == after.st_ctime_ns,
             'route capture changed during replay')
    result = analyze(log, rows, reports)
    return dict(result, writer_range=dict(start=start, end=end, sha256=digest.hexdigest()))
