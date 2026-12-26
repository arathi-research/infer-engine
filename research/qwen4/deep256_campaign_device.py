"""One exclusive, no-listener CUDA diagnostic. Only the campaign driver calls execute."""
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
    need(not sockets and pids == ([] if phase == 'R' else [pid]), 'unattributed device or listener')
    return dict(memory=row, cg=cg, phase=phase, pids=pids)


def _receive(proc, marker, limit, window, deadline):
    # R: no CUDA call yet. G: the sole CUDA context is live. D: payload
    # complete, before CUDA teardown. A partial frame can never grant exit.
    data = bytearray()
    while True:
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
                if limit == down.PHASE2_MAX_BYTES:
                    if data.count(b'\n') != 1+len(down.WIDTHS)*down.TRIPLETS or not data.endswith(b'\nD'):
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
    while now() < deadline:
        tick = now()
        unit = api.unit_info(api.LOCAL_UNIT)
        need(unit.get('InvocationID', '') in ('', owner['invocation']) and h.rt.boot_id() == owner['boot'],
             'replacement during CUDA drain')
        cg = h.hr.group_stat(owner['group'], owner['invocation'], local_sandbox=True)
        if cg['status'] != 'gone':
            safety.worker(cg, owner)
        mem = h.rt.memory_sample()
        h.clients()
        clean = (unit['ActiveState'] == 'inactive' and not unit.get('ControlGroup') and
                 not cg.get('populated') and h.hr.inventory(h.rt) == ([], []) and
                 mem['gpu_free_mib'] >= 1536 and mem['mem_available_bytes'] >= 52 << 30)
        count = h.hr.settle_count(count, clean)
        h.append(folder/'release.jsonl', count=count, memory=mem, unit=unit, cg=cg)
        if count == 10:
            h.unowned(api)
            window.budget()
            return
        time.sleep(max(0, tick+1-now()))
    raise h.Blocked('unverified CUDA drain')


def _probe(window, name, validate):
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
    save(folder/'request.json', dict(before=before, command=command))
    owner = None
    started = now()
    with (folder/'device.log').open('xb') as log, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0) as proc:
        try:
            for marker in (b'R', b'G', b'D'):
                payload = _receive(proc, marker, spec['stdout_max_bytes'] if marker == b'D' else 0,
                                   window, started+30)
                if marker == b'R':
                    info = guard.units(unit)[unit]
                    owner = dict(guard.binding(info), boot=h.rt.boot_id())
                    identity = h.rt.identity(int(info['MainPID']))
                    need(api.unit_info(unit)['Transient'] == 'yes' and owner['boot'] == window.owner['boot'],
                         'wrong transient or boot')
                    save(folder/'owner.json', dict(owner=owner, identity=identity))
                sample = _sample(window, unit, spec, owner, identity, marker.decode())
                h.append(folder/'safety.jsonl', **sample)
                need(proc.stdin.write(marker) == 1, 'incomplete CUDA grant')
        except EOFError as exc:
            # This is not a host failure only for a diagnosed, cleanly
            # released numerical/dispatch rejection by the bound probe.
            if owner and proc.wait(timeout=5) == 2 and (folder/'device.log').read_bytes().startswith(b'cuda-down: '):
                raise panel.Invalid('device parity or dispatch rejected; no further probes') from exc
            raise
        finally:
            proc.stdin.close()
            rc = proc.wait(timeout=36)
            if owner:
                _drain(window, api, owner, folder)
            else:
                h.unowned(api)
        need(rc == 0 and not proc.stdout.read(1), 'unsuccessful or trailing CUDA output')
    after = h.rt.memory_sample()
    need(all(before[k] == after[k] for k in h.picker_paging.COUNTERS), 'paging during CUDA diagnostic')
    save(folder/'receipt.json', dict(rc=rc, elapsed_s=now()-started, bytes=len(payload), after=after))
    return payload


def execute(window, fixtures, validate):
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
        raw = _probe(win, ORDER[2], validate)
        with (win.work/'events.jsonl').open('xb') as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        try:
            result = down.decide(raw, control, candidate, symbols=symbols)
        except ValueError as exc:
            raise panel.Invalid('invalid phase-2 evidence') from exc
        save(win.work/'device.json', result)
        return dict(micro=result, serving=False, reason='no complete serving bracket inside the reserved window')
    return window.execute(compare)
