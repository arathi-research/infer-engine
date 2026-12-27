"""One exclusive, no-listener CUDA diagnostic. Only the campaign driver calls execute."""
import hashlib
from pathlib import Path
import os
import select
import subprocess
import time

import deep256_campaign_down as down
import deep256_host as h
from deep256_host import guard, need, now, save
import deep256_nano_guard as safety
import deep256_panel as panel

ORDER = ['phase0_control', 'phase0_split', 'phase2']
# Three bounded units (30 s + 5 s stop + 30 s drain), predecessor release
# and admission overhead. A further three serving arms plus grader reserve
# cannot fit within the 360 s work allowance, even before recovery.
UNIT_S = 65


def prepare(run, track, fixtures):
    stage = run/'cuda-down'
    manifest = guard.load(stage/'build.json')
    need(track == manifest['track'] == 'cuda-down' and manifest['protocol'] == 1 and
         manifest['engine_sha256'] == down.PINS['helpfix'] and manifest['probe_order'] == ORDER and
         manifest['unit_properties'] == down.UNIT_PROPERTIES and manifest['host_floors'] == down.HOST_FLOORS,
         'unapproved device recipe')
    down.verify_build(manifest)
    binary = stage/'cuda-down-probe'
    library = Path(manifest['installed_cuda_compile'][0]).parent.parent/'lib64'
    symbols = down._symbols(manifest['symbols'])
    probes = down._probe_specs(stage, binary, library, symbols)
    need(probes == manifest['probes'] and guard.sha(binary) == manifest['outputs'][str(binary)]['sha256'],
         'device command or binary drift')
    return dict(profile='SOLO', order=ORDER, minimum_s=len(ORDER)*UNIT_S+55, arm_s=UNIT_S,
                primary='mixed_phase2_cuda_events', workload=down.workload_evidence(), symbols=symbols,
                probes=probes, properties=down.UNIT_PROPERTIES, warmups=down.WARMUPS,
                launches=down.LAUNCHES, triplets=down.TRIPLETS, serving=False)


def _sample(window, unit, spec, owner, identity, phase):
    window.budget()
    window.lane.check()
    h.clients()
    info = guard.units(unit)[unit]
    h.same_owner(info, owner)
    pid = identity['pid']
    need(int(info['MainPID']) == pid and h.rt.identity(pid) == identity and
         h.rt.cgroup_members(owner['group']) == [pid] and guard.pidgroup(pid) == owner['group'],
         'unowned CUDA process')
    proc = Path('/proc', str(pid))
    binary = Path(spec['probe_argv'][0])
    need((proc/'exe').resolve() == binary and (proc/'cwd').resolve() == Path(spec['cwd']) and
         (proc/'cmdline').read_bytes().decode().rstrip('\0').split('\0') == spec['probe_argv'] and
         sorted((proc/'environ').read_bytes().decode().rstrip('\0').split('\0')) ==
         sorted(k+'='+v for k, v in spec['env'].items()), 'unbound CUDA command or environment')
    if phase == 'R':
        need(guard.sha(proc/'exe') == window.plan['inputs'][str(binary)]['sha'], 'different CUDA executable')
    group = guard.cgpath(owner['group'])
    need((group/'memory.max').read_text().strip() == str(1 << 30), 'wrong CUDA memory limit')
    cg = h.hr.group_stat(owner['group'], owner['invocation'], local_sandbox=True)
    safety.worker(cg, owner)
    row = h.rt.memory_sample()
    h.floors(row, cg)
    sockets, pids = h.hr.inventory(h.rt)
    # Between R and G the single allowed process may still be creating
    # its context. From G through D it must remain the only compute PID.
    allowed = ([], [pid]) if phase == 'initializing' else (([],) if phase == 'R' else ([pid],))
    need(not sockets and pids in allowed, 'unattributed device or listener')
    return dict(memory=row, cg=cg, phase=phase, pids=pids, observed=now())


def _receive(proc, marker, limit, window, deadline, observe=None, *, text_rows=None):
    # R: no CUDA call yet. G: the sole CUDA context is live. D: payload
    # complete, before CUDA teardown. A partial frame can never grant exit.
    data = bytearray()
    while True:
        if observe is not None:
            observe()
        left = min(window.budget(), deadline-now())
        need(left > 0, 'CUDA handshake expired')
        if not select.select([proc.stdout], [], [], min(.25, left))[0]:
            continue
        chunk = os.read(proc.stdout.fileno(), min(65536, limit+2-len(data)))
        if not chunk:
            raise EOFError('probe exited before owner acknowledgement')
        data.extend(chunk)
        need(len(data) <= limit+1, 'oversize device evidence')
        need(limit or data == marker, 'unexpected device checkpoint')
        if data.endswith(marker):
            if marker == b'D':
                # A full-phase header or an interior byte can contain D. The
                # two binary frames have an exact size and end in guard bytes.
                if text_rows is not None or limit == down.PHASE2_MAX_BYTES:
                    rows = text_rows if text_rows is not None else 1 + len(down.WIDTHS)*down.TRIPLETS
                    if data.count(b'\n') != rows or not data.endswith(b'\nD'):
                        continue
                elif b'\n' not in data or len(data) != data.index(10)+2+down.PHASE0_FRAME_BYTES:
                    continue
            return bytes(data[:-1])


def _drain(window, api, owner, folder):
    # --wait + --collect may remove a naturally exited transient before
    # systemd exposes an inactive timestamp. Start ten clean samples only
    # after wait() has returned and the bound generation has disappeared.
    deadline = now()+30
    count = 0
    gone = None
    while now() < deadline:
        tick = now()
        unit = api.unit_info(api.LOCAL_UNIT)
        need(h.rt.boot_id() == window.owner['boot'], 'boot changed during CUDA drain')
        if owner is None:
            # No R marker. A denied start still needs ten clean observations,
            # and an unknown generation must not be stopped or reselected over.
            need(not unit.get('InvocationID') and not unit.get('ControlGroup') and
                 unit.get('ActiveState') == 'inactive', 'unattributed CUDA startup')
            cg = {'status': 'unbound'}
        else:
            need(unit.get('InvocationID', '') in ('', owner['invocation']), 'replacement during CUDA drain')
            cg = h.hr.group_stat(owner['group'], owner['invocation'], local_sandbox=True)
            if cg['status'] != 'gone':
                safety.worker(cg, owner)
        mem = h.rt.memory_sample()
        h.clients()
        clean = (unit['ActiveState'] == 'inactive' and not unit.get('ControlGroup') and
                 not cg.get('populated') and h.hr.inventory(h.rt) == ([], []) and
                 mem['gpu_free_mib'] >= 1536 and mem['mem_available_bytes'] >= 52 << 30)
        count = h.hr.settle_count(count, clean)
        # A missing cgroup is not a zero worker counter. Establish a new
        # host-only baseline *after* proven exit, never at the last live D.
        if not clean or cg['status'] != 'gone':
            gone = None
        elif gone is None:
            gone = mem
        h.append(folder/'release.jsonl', count=count, memory=mem, unit=unit, cg=cg, observed=now())
        if count == 10:
            h.unowned(api)
            window.end_unit(api.LOCAL_UNIT)
            window.budget()
            return gone
        time.sleep(max(0, tick+1-now()))
    raise h.Blocked('unverified CUDA drain')


def _check_paging(before, gone, after):
    """No affected timing is admissible. Only a late read is probe-local."""
    counters = h.picker_paging.COUNTERS
    if gone is not None:
        need(all(gone[k] == before[k] for k in counters), 'paging before proven CUDA exit')
    need(after['oom_kill'] == before['oom_kill'] and after['pswpout'] == before['pswpout']
         and after['pswpin'] >= before['pswpin'], 'unsafe host counters during CUDA diagnostic')
    if after['pswpin'] != before['pswpin']:
        need(gone is not None, 'paging without a proven CUDA exit')
        raise panel.Invalid('host swap-in after CUDA exit; timing rejected')


def _diagnosed_rejection(rc, log):
    # A CUDA/runtime/transport failure can never masquerade as an ordinary
    # unsupported dispatch or a numerical comparison failure.
    return rc == 2 and log.startswith(b'cuda-down: parity: ') and log.count(b'\n') == 1 and log.endswith(b'\n')


def _probe(window, name, validate, capture=None):
    validate()
    spec = window.plan['spec']['probes'][name]
    window.budget(UNIT_S)
    h.hr.assert_switch_lease(h.rt, retained=True)
    window.lane.transition('arm', name)
    h.unowned(h.rt)
    h.clients()
    api = h.TrialRuntime()
    unit = api.LOCAL_UNIT
    h.unowned(api)
    before = h.rt.memory_sample()
    need(before['gpu_free_mib'] >= 4096 and before['mem_available_bytes'] >= 9 << 30, 'CUDA admission floor')
    folder = window.work/name
    folder.mkdir()
    command = ['systemd-run', '--user', '--quiet', '--collect', '--wait', '--pipe', '--unit='+unit,
               '--working-directory='+spec['cwd'], *('--property='+k+'='+v for k, v in down.UNIT_PROPERTIES.items()),
               *spec['argv']]
    started = now()
    save(folder/'request.json', dict(before=before, command=command, observed=started))
    owner = None
    rejected = False
    last = started

    def observe(phase=None):
        nonlocal last
        if phase is None and now()-last < 1:
            return
        phase = phase or ('initializing' if marker == b'G' else 'running')
        sample = _sample(window, unit, spec, owner, identity, phase)
        h.append(folder/'safety.jsonl', **sample)
        need(sample['observed']-last <= 3, 'CUDA worker observation gap')
        last = sample['observed']
        return sample
    with (folder/'device.log').open('xb') as log, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0) as proc:
        window.begin_unit(unit)
        try:
            for marker in (b'R', b'G', b'D'):
                payload = _receive(proc, marker, spec['stdout_max_bytes'] if marker == b'D' else 0,
                                   window, started+30, observe if owner else None, text_rows=spec.get('text_rows'))
                if marker == b'R':
                    info = guard.units(unit)[unit]
                    owner = dict(guard.binding(info), boot=h.rt.boot_id())
                    identity = h.rt.identity(int(info['MainPID']))
                    need(api.unit_info(unit)['Transient'] == 'yes' and owner['boot'] == window.owner['boot'],
                         'wrong transient or boot')
                    save(folder/'owner.json', dict(owner=owner, identity=identity))
                sample = observe(marker.decode())
                if marker == b'D' and capture is not None:
                    # Keep only a reference until the window has returned. No
                    # hashing, file I/O or scoring in the CUDA acknowledgement.
                    capture.update(payload=payload, before=before, at_done=sample['memory'],
                                   done_s=sample['observed']-started, after=None)
                need(now() < started+30 and proc.stdin.write(marker) == 1, 'incomplete CUDA grant')
        except EOFError:
            # This is not a host failure only for a diagnosed, cleanly
            # released numerical/dispatch rejection by the bound probe.
            if not owner or not _diagnosed_rejection(proc.wait(timeout=5), (folder/'device.log').read_bytes()):
                raise
            rejected = True
        finally:
            proc.stdin.close()
            rc = proc.wait(timeout=36)
            gone = _drain(window, api, owner, folder)
        clean = rc == (2 if rejected else 0) and not proc.stdout.read(1)
        save(folder/'exit.json', dict(rc=rc, clean=clean, parity_rejected=rejected))
        need(clean, 'unsuccessful or trailing CUDA output')
    after = h.rt.memory_sample()
    if capture:
        capture['after'] = after
    _check_paging(before, gone, after)
    if rejected:
        raise panel.Invalid('device parity or dispatch rejected; no further probes')
    save(folder/'receipt.json', dict(rc=rc, elapsed_s=now()-started, bytes=len(payload), after=after))
    return payload


def _record_rejection(folder, capture):
    # Deliberately separate names and schema from admissible event files.
    raw = capture['payload']
    path = folder/'rejected-phase2.bin'
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600), 'wb') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
        os.fchmod(out.fileno(), 0o400)
    counters = {when: ({k: capture[when][k] for k in h.picker_paging.COUNTERS}
                       if capture[when] is not None else None) for when in ('before', 'at_done', 'after')}
    save(folder/'rejected-phase2.json', dict(status='rejected', scoreable=False, phase='D', bytes=len(raw),
                                             sha256=hashlib.sha256(raw).hexdigest(),
                                             done_s=capture['done_s'], host=counters))


def execute(window, fixtures, validate):
    capture = {}

    def compare(win):
        symbols = win.plan['spec']['symbols']
        win.budget(3*UNIT_S)
        control = _probe(win, ORDER[0], validate)
        win.budget(2*UNIT_S)
        candidate = _probe(win, ORDER[1], validate)
        try:
            parity = down.phase0_evidence(control, candidate, symbols=symbols)
        except ValueError as exc:
            raise panel.Invalid('full grouped phase failed parity or dispatch') from exc
        save(win.work/'phase0.json', parity)
        raw = _probe(win, ORDER[2], validate, capture)
        return raw, control, candidate, symbols

    try:
        # Even a late host violation or a failing ledger.finish must prevent
        # publication of ordinary timing evidence.
        raw, control, candidate, symbols = window.execute(compare)
        try:
            result = down.decide(raw, control, candidate, symbols=symbols)
        except ValueError as exc:
            raise panel.Invalid('invalid phase-2 evidence') from exc
    except BaseException as exc:
        if capture:
            try:
                _record_rejection(window.work, capture)
            except OSError as error:
                exc.add_note(f'failed to preserve rejected diagnostics: {type(error).__name__}')
        raise
    with (window.work/'events.jsonl').open('xb') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    save(window.work/'device.json', result)
    return dict(micro=result, serving=False, reason='no complete serving bracket inside the reserved window')
