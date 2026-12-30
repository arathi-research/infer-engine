"""Exclusive, bounded execution of the standalone guarded inference binary."""
import json
import os
from pathlib import Path
import select
import shutil
import stat
import subprocess

import deep256_campaign_guard as campaign

MAX_OUTPUT = 4 << 20
TRIAL_SECONDS = 145
_SESSION_OPTIONS = ('--session-cache-mib', '--session-gdn', '--session-first', '--session-probe')
_ATTACHED_OPTIONS = tuple(option + '=' for option in _SESSION_OPTIONS)
_ARM_NAMES = ('A1', 'B1', 'B2', 'A2')


def trial_seconds(track):
    if track == campaign.NATIVE_CANARY:
        return 240
    return 5400 if track == campaign.NATIVE_LONG else TRIAL_SECONDS


def properties(track):
    return ('Type=exec', 'KillMode=control-group', f'RuntimeMaxSec={trial_seconds(track)}s',
            'TimeoutStopSec=5s', 'MemoryMax=53G', 'MemorySwapMax=0',
            'TasksMax=512', 'LimitCORE=0', 'UMask=0077', 'Restart=no')


def _has_session_option(argv):
    return any(arg in _SESSION_OPTIONS or arg.startswith(_ATTACHED_OPTIONS) for arg in argv)


def _session_requests(run, arm):
    return run / ('requests-' + arm[0] + '.json')


def _bound_canary_command(folder, binary, argv):
    return (folder.is_absolute() and '..' not in folder.parts and folder.parent.name == 'comparison' and
            folder.name == 'A1' and binary == folder.parent.parent/'infer-canary' and
            argv[:6:2] == ['--pack', '--native', '--ple-gguf'] and argv[6:] == ['--guarded'] and
            all('\0' not in arg and Path(arg).is_absolute() for arg in argv[1:6:2]))


def _bound_session_command(folder, binary, argv, *, track):
    """Recognize only the canonical session invocation, independently of its receipt."""
    run = folder.parent.parent
    if track not in campaign.NATIVE_SESSIONS or folder.name not in _ARM_NAMES:
        return False
    candidate = folder.name[0] == 'B'
    slots = '8192' if track in campaign.FIXED_PLACEMENTS and candidate else '4096'
    suffix = []
    if track == campaign.NATIVE_LONG:
        if folder.name != 'A1':
            return False
        suffix = ['--session-gdn', 'host']
    elif track == campaign.NATIVE_GDN:
        suffix = ['--session-gdn', 'device' if candidate else 'host']
    elif track in campaign.FIXED_PLACEMENTS:
        suffix = ['--session-gdn', 'host', '--session-first']
        if track == campaign.NATIVE_TAIL and folder.name not in campaign.PROBE_TAIL:
            return False
        if track in (campaign.NATIVE_RELEASE, campaign.NATIVE_TAIL):
            suffix.append('--session-probe')
    return (folder.is_absolute() and '..' not in folder.parts and folder.parent.name == 'comparison' and
            binary == run / 'infer-engine' and argv[:6:2] == ['--pack', '--native', '--ple-gguf'] and
            all('\0' not in arg and Path(arg).is_absolute() for arg in argv[1:6:2]) and
            argv[6:] == ['--context', '262144', '--workers', '13', '--expert-slots', slots,
                         '--requests-file', str(_session_requests(run, folder.name)), '--guarded',
                         '--session-cache-mib', '512', *suffix])


def _rows(payload, count):
    if not payload.endswith(b'\n') or payload.count(b'\n') != count:
        raise ValueError('incorrect native output row count')
    def reject_constant(value):
        raise ValueError('nonfinite native JSON')
    def unique_object(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError('duplicate native JSON key')
            obj[key] = value
        return obj
    result = [json.loads(line, parse_constant=reject_constant, object_pairs_hook=unique_object)
              for line in payload.splitlines()]
    if len(result) != count or any(not isinstance(row, dict) for row in result):
        raise ValueError('native output must contain JSON objects')
    return result


def _receive(proc, marker, limit, rows, deadline, observe, now, *, bare=False):
    data = bytearray()
    while True:
        observe()
        left = deadline - now()
        if left <= 0:
            raise TimeoutError('native handshake expired')
        if not select.select([proc.stdout], [], [], min(.25, left))[0]:
            continue
        chunk = os.read(proc.stdout.fileno(), min(65536, limit + 2 - len(data)))
        if not chunk:
            raise EOFError('native worker exited before handshake')
        data.extend(chunk)
        if len(data) > limit + 1:
            raise ValueError('native output exceeds bound')
        if marker != b'D' or bare:
            if data != marker:
                raise ValueError('invalid native checkpoint')
            return b''
        if data.endswith(b'\nD'):
            payload = bytes(data[:-1])
            _rows(payload, rows)
            return payload


def _arm_folder(window, binary, argv, binary_sha, rows, arm):
    plan = window.plan
    track = plan['track']
    session = track in campaign.NATIVE_SESSIONS
    canary = track == campaign.NATIVE_CANARY
    if canary:
        import native_canary_plan as ticket
    elif track == campaign.NATIVE_SESSION:
        import native_session_plan as ticket
    elif track == campaign.NATIVE_REPAIRS:
        import native_repair_plan as ticket
    elif track == campaign.NATIVE_PAYBACK:
        import native_payback_plan as ticket
    elif track == campaign.NATIVE_GDN:
        import native_gdn_plan as ticket
    elif track == campaign.NATIVE_FIRST:
        import native_first_plan as ticket
    elif track == campaign.NATIVE_QUALIFY:
        import native_qualify_plan as ticket
    elif track == campaign.NATIVE_RELEASE:
        import native_release_plan as ticket
    elif track == campaign.NATIVE_TAIL:
        import native_tail_plan as ticket
    elif track == campaign.NATIVE_LONG:
        import native_long_plan as ticket
    elif track == campaign.NATIVE_PARITY:
        import native_parity_plan as ticket
    elif track == campaign.NATIVE_PREFILL:
        import native_prefill_plan as ticket
    else:
        raise ValueError('invalid native arm ticket')
    expected_rows = ticket.NROWS if session or canary else 5
    if (plan['track'] != ticket.TRACK or type(plan['issue']) is not int or plan['issue'] != ticket.ISSUE or
            arm not in _ARM_NAMES or (canary and arm != 'A1') or rows != expected_rows or window.pending_unit is not None):
        raise ValueError('invalid native parity arm')

    run = window.run
    work = run/'comparison'
    folder = work/arm
    template = run/'requests.json'
    requests = _session_requests(run, arm) if session or canary else template
    spec = plan['diagnostic']['specs'][arm]
    base = plan['argv']
    if canary:
        allowed = _bound_canary_command(folder, binary, argv) and argv == base
    else:
        allowed = (_bound_session_command(folder, binary, argv, track=track)
                   if session else not _has_session_option(argv))
        allowed = allowed and base[-3:] == ['--requests-file', str(template), '--guarded']
    if (not allowed or window.work != work or len(spec['requests']) != expected_rows or _has_session_option(base) or
            any(option in base for option in ('--boundary-file', '--boundary-id', '--prefill-mode',
                                               '--study-file', '--study-id'))):
        raise ValueError('unbound native parity invocation')

    for path in (run, work):
        st = path.lstat()
        if (path.resolve(strict=True) != path or not stat.S_ISDIR(st.st_mode) or
                stat.S_IMODE(st.st_mode) != 0o700 or st.st_uid != os.getuid()):
            raise ValueError('unprotected native parity directory')
    request_stat = requests.lstat()
    if (not stat.S_ISREG(request_stat.st_mode) or request_stat.st_uid != os.getuid() or request_stat.st_nlink != 1 or
            ((session or canary) and stat.S_IMODE(request_stat.st_mode) != 0o400)):
        raise ValueError('invalid native parity requests file')
    if (binary, argv, binary_sha) != ticket.command(run, plan, arm):
        raise ValueError('unbound native parity invocation')

    # Never reopen or clean up an arm that was started, including a failed arm.
    parent = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not os.path.samestat(os.fstat(parent), st):
            raise ValueError('native parity directory changed')
        os.mkdir(arm, mode=0o700, dir_fd=parent)
        created = os.stat(arm, dir_fd=parent, follow_symlinks=False)
        if (not stat.S_ISDIR(created.st_mode) or stat.S_IMODE(created.st_mode) != 0o700 or
                created.st_uid != os.getuid() or folder.resolve(strict=True) != folder or
                not os.path.samestat(created, folder.lstat())):
            raise ValueError('invalid native parity arm directory')
    finally:
        os.close(parent)
    return folder


def run_worker(window, binary: Path, argv: list[str], binary_sha: str, rows: int, *,
               arm: str | None = None) -> list[dict]:
    # Imports are deferred so independent framing checks remain portable.
    import deep256_campaign_device as device
    import deep256_host as h
    import deep256_nano_guard as safety

    need, now, guard = h.need, h.now, h.guard
    binary = Path(binary)
    need(binary.is_absolute() and binary.resolve() == binary and binary.is_file(), 'invalid native binary')
    track = window.plan['track']
    canary = track == campaign.NATIVE_CANARY
    need(type(rows) is int and rows > 0 and isinstance(argv, list) and
         all(isinstance(arg, str) for arg in argv) and argv.count('--guarded') == 1 and
         argv.count('--requests-file') == (0 if canary else 1), 'invalid native invocation')
    if not canary:
        index = argv.index('--requests-file')
        need(index + 1 < len(argv) and Path(argv[index + 1]).is_absolute(), 'invalid requests path')
    need(arm is not None or track not in campaign.NATIVE_COMPARISONS, 'native comparison requires an arm')
    need(_has_session_option(argv) == (track in campaign.NATIVE_SESSIONS), 'native session requires a bound arm')
    need(arm is not None or rows == 5, 'invalid native worker row count')
    need(arm is not None or not any(option in argv for option in
                                    ('--prefill-mode', '--study-file', '--study-id')),
         'native prefill requires a bound arm')
    need(guard.sha(binary) == binary_sha, 'native binary drift')
    seconds = trial_seconds(track)
    window.budget(seconds + 40)
    h.hr.assert_switch_lease(h.rt, retained=True)
    window.lane.check()
    h.unowned(h.rt)
    h.clients()
    api = h.TrialRuntime()
    unit = api.LOCAL_UNIT
    h.unowned(api)
    need(api.unit_info(unit)['LoadState'] == 'not-found', 'native unit collision')
    before = h.rt.memory_sample()
    need(before['gpu_free_mib'] >= 1536 and before['mem_available_bytes'] >= 8 << 30 and
         shutil.disk_usage(window.work).free >= 16 << 30, 'native admission floor')
    if arm is None:
        folder = window.work/'native-worker'
        folder.mkdir(mode=0o700)
    else:
        folder = _arm_folder(window, binary, argv, binary_sha, rows, arm)
    env = {'HOME': str(folder), 'PATH': '/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES': '0',
           'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
    command = ['systemd-run', '--user', '--quiet', '--pipe', '--collect', '--wait', '--unit='+unit,
               '--working-directory='+str(folder), *('--property='+p for p in properties(track)),
               '/usr/bin/env', '-i', *(k+'='+v for k, v in env.items()), str(binary), *argv]
    h.save(folder/'request.json', dict(command=command, before=before, binary_sha256=binary_sha))
    started = now()
    owner = identity = None
    executable_stat = None
    last = started
    next_update = started + 300
    marker = b'R'
    acknowledged_done = False
    proc = None

    def observe(phase=None):
        nonlocal last, executable_stat, next_update
        window.budget()
        window.lane.check()
        h.hr.assert_switch_lease(h.rt, retained=True)
        h.clients()
        if phase is None and now()-last < 1:
            return
        if owner is None:
            mem = h.rt.memory_sample()
            need(h.rt.boot_id() == window.owner['boot'] and h.hr.inventory(h.rt) == ([], []) and
                 mem['gpu_free_mib'] >= 1536 and mem['mem_available_bytes'] >= 8 << 30 and
                 shutil.disk_usage(window.work).free >= 16 << 30, 'unsafe native startup')
            observed = now()
            need(observed-last <= 3, 'native observation gap')
            h.append(folder/'safety.jsonl', phase='startup', memory=mem, observed=observed)
            last = observed
            return
        info = api.unit_info(unit)
        h.same_owner(info, owner)
        pid = identity['pid']
        need(h.rt.boot_id() == owner['boot'] == window.owner['boot'] and
             int(info['MainPID']) == pid and h.rt.identity(pid) == identity and
             h.rt.cgroup_members(owner['group']) == [pid] and guard.pidgroup(pid) == owner['group'],
             'native process identity changed')
        path = Path('/proc')/str(pid)
        status = dict(line.split(':', 1) for line in (path/'status').read_text().splitlines() if ':' in line)
        need(all(int(value) == os.getuid() for value in status['Uid'].split()) and
             all(int(value) == os.getgid() for value in status['Gid'].split()),
             'native worker user or group changed')
        exe = path/'exe'
        stat = exe.stat()
        current_stat = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if phase == 'R':
            need(guard.sha(exe) == binary_sha, 'native executable hash changed')
            after = exe.stat()
            need(current_stat == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
                 'native executable changed during hashing')
            executable_stat = current_stat
        need(executable_stat is not None and current_stat == executable_stat and exe.resolve() == binary and
             (path/'cwd').resolve() == folder and
             (path/'cmdline').read_bytes().decode().rstrip('\0').split('\0') == [str(binary), *argv] and
             sorted((path/'environ').read_bytes().decode().rstrip('\0').split('\0')) ==
             sorted(k+'='+v for k, v in env.items()), 'native process command changed')
        group = guard.cgpath(owner['group'])
        need((group/'memory.max').read_text().strip() == str(53 << 30), 'native memory limit changed')
        cg = h.hr.group_stat(owner['group'], owner['invocation'], local_sandbox=True)
        safety.worker(cg, owner)
        mem = h.rt.memory_sample()
        h.floors(mem, cg)
        need(shutil.disk_usage(window.work).free >= 16 << 30, 'native disk floor')
        sockets, pids = h.hr.inventory(h.rt)
        stage = phase or ('initializing' if marker == b'G' else 'running')
        allowed = ([], [pid]) if stage == 'initializing' else (([],) if stage == 'R' else ([pid],))
        need(not sockets and pids in allowed, 'unattributed native device or listener')
        observed = now()
        need(observed-last <= 3, 'native observation gap')
        h.append(folder/'safety.jsonl', phase=stage, memory=mem, cg=cg, pids=pids, observed=observed)
        last = observed
        if observed >= next_update:
            print(f'long: {int(observed-started)} s elapsed, {mem["gpu_free_mib"]} MiB VRAM free, '
                  f'{mem["mem_available_bytes"] / (1 << 30):.2f} GiB RAM available', flush=True)
            next_update = observed + 300

    def drain():
        h.hr.assert_switch_lease(h.rt, retained=True)
        device._drain(window, api, owner, folder)

    with (folder/'stderr.log').open('xb') as log:
        window.begin_unit(unit)
        try:
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
        except BaseException:
            try:
                drain()
            except BaseException:
                window.unsafe = True
                raise
            raise
        try:
            for marker in (b'R', b'G', b'D'):
                if canary and marker == b'D':
                    import native_canary_http
                    payload = native_canary_http.receive(proc, identity, h, window.plan, rows, started+seconds, observe)
                else:
                    payload = _receive(proc, marker, MAX_OUTPUT if marker == b'D' else 0, rows,
                                       started+seconds, observe, now)
                if marker == b'D':
                    output_at = now()
                if marker == b'R':
                    info = guard.units(unit)[unit]
                    owner = dict(guard.binding(info), boot=h.rt.boot_id())
                    identity = h.rt.identity(int(info['MainPID']))
                    need(api.unit_info(unit)['Transient'] == 'yes' and owner['boot'] == window.owner['boot'],
                         'wrong native transient or boot')
                    h.save(folder/'owner.json', dict(owner=owner, identity=identity))
                observe(marker.decode())
                if marker == b'G':
                    # Context exists, model not loaded. This is not a decode timer.
                    load_at = now()
                need(now() < started+seconds and proc.stdin.write(marker) == 1, 'incomplete native grant')
                if marker == b'D':
                    acknowledged_done = True
        finally:
            proc.stdin.close()
            observation_error = None
            while True:
                left = started+seconds+6-now()
                if left <= 0:
                    window.unsafe = True
                    raise h.Blocked('native process did not exit; unit remains bound')
                try:
                    rc = proc.wait(timeout=min(.25, left))
                    break
                except subprocess.TimeoutExpired:
                    if not acknowledged_done and observation_error is None:
                        try:
                            observe()
                        except BaseException as exc:
                            observation_error = exc
            try:
                drain()
            except BaseException:
                window.unsafe = True
                raise
            if observation_error is not None:
                raise observation_error
        need(rc == 0 and not proc.stdout.read(1), 'native worker failed or emitted trailing output')
    result = _rows(payload, rows)
    with os.fdopen(os.open(folder/'output.jsonl', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as out:
        out.write(payload)
        out.flush()
        os.fsync(out.fileno())
    h.save(folder/'receipt.json', dict(rc=rc, elapsed_s=now()-started, bytes=len(payload), rows=len(result),
                                      load_at=load_at, output_at=output_at, load_and_generate_s=output_at-load_at))
    return result
