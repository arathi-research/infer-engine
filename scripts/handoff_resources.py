"""Read-only cgroup-v2 evidence and lease-held admission for next128 handoffs."""
import os
from pathlib import Path
import re
import select
import time

CG = Path('/sys/fs/cgroup')
GIB = 1024 ** 3
CLOCK_TICKS = os.sysconf('SC_CLK_TCK')


def numbers(path):
    return {key: int(value) for key, value in (line.split() for line in path.read_text().splitlines())}


def procgroup(proc):
    groups = [line[3:] for line in (proc / 'cgroup').read_text().splitlines() if line.startswith('0::/')]
    if len(groups) != 1:
        raise ValueError('unresolved process cgroup')
    return groups[0]


def group_path(group):
    path = CG / group.lstrip('/')
    if not group.startswith('/') or path.resolve() != path or not path.is_relative_to(CG):
        raise ValueError('invalid cgroup path')
    return path


def group_stat(group, invocation, *, local_sandbox=False):
    path = group_path(group)
    try:
        ident = path.stat()
        # Never combine a deleted cgroup's counters with its successor's identity.
        stat = numbers(path / 'memory.stat')
        data = {'status': 'observed', 'inode': ident.st_ino, 'device': ident.st_dev,
                'memory.stat': {key: stat[key] for key in ('pswpin', 'pswpout')},
                'memory.events': numbers(path / 'memory.events'),
                'memory.current': int((path / 'memory.current').read_text()),
                'memory.swap.current': int((path / 'memory.swap.current').read_text()),
                'memory.pressure': (path / 'memory.pressure').read_text().strip(),
                'populated': numbers(path / 'cgroup.events')['populated']}
        if local_sandbox:
            data['memory.swap.max'] = (path / 'memory.swap.max').read_text().strip()
        end = path.stat()
        if (ident.st_dev, ident.st_ino) != (end.st_dev, end.st_ino):
            data = {'status': 'generation_changed'}
    except FileNotFoundError:
        data = {'status': 'gone' if not path.exists() else 'missing_evidence'}
    return dict(data, group=group, invocation=invocation)


# ss joins the socket dump to a process FD scan. A number somewhere in a comm
# string, a partial users: tuple or a PID on another socket is not attribution.
_OWNER = r'\("[^"\\(),\x00-\x1f]*",pid=([1-9][0-9]*),fd=([0-9]+)\)'
_SOCKET = re.compile(r'users:\((?P<owners>' + _OWNER + '(?:,' + _OWNER + r')*)\)'
                     r'(?:\s+uid:(?P<uid>[0-9]+))?\s+ino:(?P<inode>[1-9][0-9]*)\s+'
                     r'sk:(?P<cookie>[0-9a-fA-F]+)(?P<extra>(?:\s+.*)?)')


def socket_records(rt, text):
    records = []
    for line in text.splitlines():
        fields = line.split(None, 5)
        rt.require(len(fields) == 6 and fields[0] == 'LISTEN', 'unattributed or malformed listener')
        port = fields[3].rsplit(':', 1)[-1]
        match = _SOCKET.fullmatch(fields[5])
        rt.require(port in ('8080', '18080') and match and fields[5].count('users:') == 1,
                   'incomplete listener owner evidence')
        rt.require(int(match['uid'] or 0) == os.getuid(), 'listener socket owner mismatch')
        socket = {'inode': int(match['inode']), 'port': port, 'cookie': int(match['cookie'], 16)}
        rt.require(socket['cookie'] > 0, 'listener socket generation unavailable')
        groups = [s[7:] for s in match['extra'].split() if s.startswith('cgroup:')]
        if groups:
            rt.require(len(groups) == 1 and groups[0].startswith('/'), 'ambiguous listener socket cgroup')
            socket['socket_group'] = groups[0]
        for pid, fd in re.findall(_OWNER, match['owners']):
            records.append(dict(socket, pid=int(pid), fd=int(fd)))
    return records


def inventory(rt):
    resp = rt.command(['ss', '-H', '-O', '-ltnpe', '( sport = :8080 or sport = :18080 )'], timeout=2)
    rt.require(not resp.stderr.strip(), 'incomplete socket inventory')
    sockets = socket_records(rt, resp.stdout)
    gpus = rt.command(['nvidia-smi', '--id=0', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], timeout=3)
    gpu = [int(line.strip()) for line in gpus.stdout.splitlines()]
    rt.require(not gpus.stderr.strip() and all(pid > 0 for pid in gpu), 'incomplete compute inventory')
    return sockets, gpu


def observation_state(row):
    """Private, serializable continuity evidence shared by consecutive sampler processes."""
    return {key: row[key] for key in ('boot_id', 'groups', 'processes')}


def boot_tick():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME) * CLOCK_TICKS // 1_000_000_000


def worker_units(rt, row=None):
    stock = (rt.FALLBACK_UNIT, rt.IQ3_UNIT, rt.SGLANG_UNIT, rt.INFER_UNIT)
    # Only retained switch observations ask collect() to inventory the local unit.
    # A legacy campaign must still reject its GPU/listener as unrelated.
    return (*stock, rt.LOCAL_UNIT) if row is not None and rt.LOCAL_UNIT in row['units'] else stock


def _observe(rt, row, pid, *, gpu, sockets, client, expected, prior, include):
    # Open proc first. A successful stat read through this directory *after*
    # pidfd_open binds the two: an old proc directory never resolves a reused PID.
    try:
        proc_fd = os.open(f'/proc/{pid}', os.O_DIRECTORY | os.O_RDONLY | os.O_CLOEXEC)
    except (FileNotFoundError, ProcessLookupError):
        raise rt.Blocked(f'PID {pid} missing before identity binding') from None
    try:
        try:
            pfd = os.pidfd_open(pid)
        except ProcessLookupError:
            raise rt.Blocked(f'PID {pid} missing before pidfd binding') from None
        try:
            proc = Path(f'/proc/self/fd/{proc_fd}')
            fields = (proc / 'stat').read_bytes().rsplit(b') ', 1)[1].split()
            generation = os.fstat(pfd)  # pidfs generation, not the reusable numeric PID
            ident = {'pid': pid, 'starttime': int(fields[19]), 'boot_id': row['boot_id'],
                     'uid': os.fstat(proc_fd).st_uid, 'pidfd_device': generation.st_dev,
                     'pidfd_inode': generation.st_ino}
            rt.require(ident['uid'] == os.getuid(), 'process owner mismatch')
            # ss/NVML initially report numeric PIDs, not pidfds. Even a live
            # managed process could be a successor if born during that scan.
            if gpu or sockets:
                rt.require(ident['starttime'] < row['inventory_start_boot_tick'],
                           'worker PID did not demonstrably predate inventory')
            rt.require(not (client and (gpu or sockets)), 'control client overlaps worker inventory')
            if expected is not None:
                rt.require(all(expected[key] == ident[key] for key in ('pid', 'starttime', 'boot_id')),
                           'control client generation changed')
            if prior:
                rt.require(all(prior.get(k) == v for k, v in ident.items()), 'inventory PID generation changed')
            poll = select.poll()
            poll.register(pfd, select.POLLIN)

            def exited():
                events = poll.poll(0)
                if not events:
                    return False
                flags = events[0][1]
                rt.require(flags & select.POLLIN and not flags & ~(select.POLLIN | select.POLLHUP),
                           'unknown pidfd state')
                return True

            def departure(*, draining=False):
                # No death inference from ENOENT, a failing identity check, or
                # a number in the GPU list. Never give a client the worker path.
                worker = (prior or {}).get('worker')
                rt.require(not client and worker and worker['unit'] in worker_units(rt, row)
                           and (not gpu or worker['gpu']) and all(s in worker['sockets'] for s in sockets),
                           'departing PID lacks matching verified worker evidence')
                current = row['units'][worker['unit']]
                rt.require(current.get('LoadState') == 'loaded' and 'InvocationID' in current and
                           'ControlGroup' in current, 'departing worker unit evidence unavailable')
                rt.require(not current.get('InvocationID') or current['InvocationID'] == worker['invocation'],
                           'departing worker unit generation changed')
                rt.require(not current.get('ControlGroup') or current['ControlGroup'] == worker['unit_group'],
                           'departing worker unit cgroup changed')
                rec = include(worker['group'])
                rt.require(rec['status'] == 'gone' or rec['status'] == 'observed' and
                           (rec['device'], rec['inode']) == (worker['device'], worker['inode']),
                           'departing worker cgroup generation uncertain')
                if draining:
                    # The leader has exited but another thread may still own GPU work.
                    rt.require(current.get('ActiveState') == 'deactivating' and
                               current.get('InvocationID') == worker['invocation'] and
                               current.get('ControlGroup') == worker['unit_group'] and
                               rec['status'] == 'observed' and rec['populated'] and
                               procgroup(proc) == worker['group'],
                               'unverified worker shutdown')
                # No current group claim. The original inventory is still busy;
                # neither ownership/readiness nor an empty barrier can use this.
                return dict(ident, status='draining_busy' if draining else 'exited_pidfd', worker=worker)

            if exited():
                return departure()
            if fields[0] == b'Z':
                return departure(draining=True)
            rt.require(fields[0] not in (b'X', b'x'), 'dead process state without pidfd exit evidence')
            try:
                group = procgroup(proc)
                rec = include(group)
                if rec['status'] == 'gone' and exited():
                    return departure()
                rt.require(rec['status'] == 'observed', 'live process cgroup evidence unavailable')
                worker = None
                if gpu or sockets:
                    units = [u for u in worker_units(rt, row)
                             if (g := row['units'][u].get('ControlGroup')) and (group == g or group.startswith(g + '/'))]
                    rt.require(len(units) == 1, 'unrelated or ambiguous worker/listener cgroup')
                    unit = units[0]
                    status = row['units'][unit]
                    rt.require(status.get('InvocationID') and status['InvocationID'] == rec['invocation'],
                               'worker invocation unavailable')
                    for socket in sockets:
                        socket_group = socket.get('socket_group')
                        rt.require(socket_group is None or socket_group == status['ControlGroup'] or
                                   socket_group.startswith(status['ControlGroup'] + '/'),
                                   'listener socket attributed to a different unit cgroup')
                        rt.require(os.readlink(proc / 'fd' / str(socket['fd'])) == f"socket:[{socket['inode']}]",
                                   'listener FD no longer identifies observed socket')
                    worker = {'unit': unit, 'unit_group': status['ControlGroup'], 'group': group,
                              'invocation': rec['invocation'], 'device': rec['device'], 'inode': rec['inode'],
                              'gpu': gpu, 'sockets': sockets}
                    if prior and prior.get('worker'):
                        rt.require(all(worker[k] == prior['worker'][k] for k in
                                       ('unit', 'unit_group', 'group', 'invocation', 'device', 'inode')),
                                   'worker changed cgroup or invocation')
                rt.require(procgroup(proc) == group, 'process cgroup changed during observation')
                generation = group_path(group).stat()
                rt.require((generation.st_dev, generation.st_ino) == (rec['device'], rec['inode']),
                           'process cgroup generation changed during observation')
                rt.require(os.fstat(proc_fd).st_uid == ident['uid'], 'process owner changed during observation')
            except (FileNotFoundError, ProcessLookupError):
                if exited():
                    return departure()
                raise
            if exited():
                return departure()
            return dict(ident, status='live', group=group, worker=worker)
        finally:
            os.close(pfd)
    finally:
        os.close(proc_fd)


def collect(rt, *, clients=(), previous=None, units=()):
    row = rt.memory_sample()
    row.update(boot_id=rt.boot_id(), pressure={name: Path('/proc/pressure', name).read_text().strip() for name in ('memory', 'io', 'cpu')})
    services = (*worker_units(rt), rt.ROUTER_UNIT, *units)
    info = {unit: rt.unit_info(unit) for unit in dict.fromkeys(services)}
    row['units'] = info
    observed = {}
    sandbox = info.get(rt.LOCAL_UNIT, {}).get('ControlGroup') if units else None
    def add(group, invocation):
        if group not in observed:
            observed[group] = group_stat(group, invocation, local_sandbox=(group == sandbox))
        return observed[group]
    def inv(group):
        return next((status['InvocationID'] for status in info.values() if status.get('ControlGroup') and
                     (group == status['ControlGroup'] or group.startswith(status['ControlGroup'] + '/'))), None)
    def include(group):
        rec = add(group, inv(group))
        parent = str(Path(group).parent)
        if parent != '/':
            add(parent, inv(parent))
        return rec
    for status in info.values():
        if status.get('ControlGroup'):
            include(status['ControlGroup'])
    row['inventory_start_boot_tick'] = boot_tick()
    sockets, gpu = inventory(rt)
    listeners, by_pid = {}, {}
    for s in sockets:
        listeners.setdefault(s['port'], []).append(s['pid'])
        by_pid.setdefault(s['pid'], []).append(s)
    controls = {c['pid'] if isinstance(c, dict) else c: c if isinstance(c, dict) else None for c in clients}
    row.update(listeners=listeners, gpu_pids=gpu, processes={})
    prior = previous.get('processes', {}) if previous else {}
    for pid in set(gpu) | by_pid.keys() | controls.keys():
        row['processes'][str(pid)] = _observe(rt, row, pid, gpu=pid in gpu, sockets=by_pid.get(pid, []),
                                              client=pid in controls, expected=controls.get(pid),
                                              prior=prior.get(str(pid)), include=include)
    # Bind the process/cgroup observations to the same systemd invocation
    # before and after the inventory. One recheck per live owning service.
    for unit in {p['worker']['unit'] for p in row['processes'].values() if p['status'] == 'live' and p['worker']}:
        end = rt.unit_info(unit)
        rt.require(all(info[unit].get(k) == end.get(k) for k in ('InvocationID', 'ControlGroup')),
                   'worker unit generation changed during inventory')
    row['groups'] = observed
    if previous:
        # Observe disappearing outgoing groups even when no worker still owns a socket.
        for group, old in previous['groups'].items():
            if group not in observed and old.get('status') == 'observed':
                add(group, inv(group))
        row['subtree_deltas'] = deltas(previous, row)
    return row


def deltas(previous, current):
    changes = {}
    for group, new in current['groups'].items():
        old = previous['groups'].get(group, {})
        if previous['boot_id'] != current['boot_id'] or new['status'] != 'observed' or old.get('status') != 'observed' or any(
                old.get(key) != new.get(key) for key in ('device', 'inode', 'invocation')):
            changes[group] = {'status': 'unknown_generation'}
            continue
        fields = {k: new['memory.stat'][k] - old['memory.stat'][k] for k in ('pswpin', 'pswpout')}
        changes[group] = {'status': ('unknown_reset' if min(fields.values()) < 0 else
                          'charged_subtree' if fields['pswpout'] else 'observed'), **fields}
        changes[group]['oom_delta'] = {k: new['memory.events'][k] - old['memory.events'][k] for k in ('oom', 'oom_kill')}
    return changes


def violations(row, baseline, *, warmed):
    failures = []
    if row['boot_id'] != baseline['boot_id']: failures.append('boot_changed')
    if row['oom_kill'] != baseline['oom_kill']: failures.append('host_oom_or_reset')
    if any(row[k] < baseline[k] for k in ('pswpin', 'pswpout')): failures.append('host_counter_reset')
    if row['mem_available_bytes'] < 8 * GIB: failures.append('host_memory')
    if warmed and row['gpu_free_mib'] < 512: failures.append('gpu_headroom')
    if any(rec.get('Result') == 'oom-kill' for rec in row['units'].values()): failures.append('unit_oom')
    for group, value in row['groups'].items():
        if value['status'] not in ('observed', 'gone'): failures.append('cgroup_evidence:' + group)
        if 'memory.swap.max' in value and (value['memory.swap.max'] != '0' or value['memory.swap.current'] != 0):
            failures.append('local_sandbox_swap:' + group)
    for group, value in row.get('subtree_deltas', {}).items():
        if value['status'] == 'unknown_reset' or any(value.get('oom_delta', {}).values()): failures.append('oom_or_reset:' + group)
    return failures


def engine_groups(rt, row):
    pids = set(row['gpu_pids']).union(*row['listeners'].values())
    groups = {row['processes'][str(pid)].get('group') for pid in pids}
    expected = {row['units'][unit].get('ControlGroup') for unit in worker_units(rt, row)} - {None, ''}
    rt.require(all(group and any(group == e or group.startswith(e + '/') for e in expected) for group in groups),
               'unrelated worker/listener present; no stop allowed')
    return {group: row['groups'][group]['inode'] for group in groups}


def local_owner(rt, row):
    """Require exclusive, positive GPU and port attribution to this local invocation."""
    unit = row['units'][rt.LOCAL_UNIT]
    invocation = unit.get('InvocationID', '')
    groups = engine_groups(rt, row)
    group = unit.get('ControlGroup')
    rt.require(unit.get('LoadState') == 'loaded' and unit.get('Transient') == 'yes' and unit.get('ActiveState') == 'active' and
               unit.get('SubState') == 'running' and re.fullmatch('[0-9a-f]{32}', invocation) and
               group and group.endswith('/' + rt.LOCAL_UNIT) and groups and row['gpu_pids'] and
               set(row['listeners']) == {'8080'} and all(g == group or g.startswith(group + '/') for g in groups),
               'local unit does not exclusively own the GPU and backend listener')
    return invocation


def check_idle_native(rt, config):
    slots = rt.api(config, '/slots', timeout=3)
    rt.require(isinstance(slots, list) and {s.get('id') for s in slots} == {0, 1, 2}, 'missing distinct native slot identities')
    rt.require(isinstance(slots, list) and len(slots) == 3 and all(
        s.get('n_ctx') == 131072 and s.get('is_processing') is False for s in slots),
        'native request active or slot evidence unavailable')
    return [{'id': s['id'], 'n_ctx': s['n_ctx'], 'is_processing': s['is_processing']} for s in slots]


def check_idle_q2(rt, config):
    return check_idle_native(rt, config)


def q2_ready(rt, config):
    return native_ready(rt, config, rt.FALLBACK_UNIT)


def native_ready(rt, config, unit_name):
    health = rt.ready(config, timeout=30)['health']; slots = check_idle_native(rt, config)
    rt.require(health.get('images') is True, 'native GPU vision absent')
    def generate():
        result = rt.api(config, '/v1/chat/completions', {'model': config['model_name'], 'messages': [
            {'role': 'user', 'content': 'What is 3+4? Answer only with the integer.'}], 'temperature': 0, 'max_tokens': 32,
            'chat_template_kwargs': {'enable_thinking': False}}, timeout=60)
        rt.require(result['choices'][0]['message']['content'].strip() == '7' and result['choices'][0]['finish_reason'] == 'stop'
                   and result['model'] == config['model_name'], 'authenticated native warm answer failed')
        return result
    generate(); before = rt.api(config, '/metrics?requests=all', timeout=5)
    response = generate(); after = rt.api(config, '/metrics?requests=all', timeout=5)
    ids = {item['id'] for item in before['requests']}; fresh = [v for v in after['requests'] if v['id'] not in ids]
    rt.require(after['totals']['requests'] == before['totals']['requests'] + 1 and len(fresh) == 1 and
               after['engine']['model'] == config['model_name'] and fresh[0]['file_mb'] == 0 and fresh[0]['file_blobs'] == 0,
               'no unique warmed native zero-expert-read receipt')
    rt.require(fresh[0].get('id') and isinstance(fresh[0]['file_mb'], (float,int))
               and type(fresh[0]['file_blobs']) is int, 'unverified expert counter types')
    row = collect(rt); groups = engine_groups(rt, row); unit = row['units'][unit_name]
    rt.require(row['gpu_free_mib'] >= 512 and row['mem_available_bytes'] >= 8 * GIB, 'warmed native headroom missing')
    rt.require(unit.get('ActiveState') == 'active' and unit.get('InvocationID') and
               row['gpu_pids'] and set(row['listeners']) == {'8080'} and groups and
               all(g == unit['ControlGroup'] or g.startswith(unit['ControlGroup'] + '/') for g in groups), 'native ownership failed')
    return {'passed': True, 'boot_id': row['boot_id'], 'monotonic': row['monotonic'], 'invocation': unit['InvocationID'],
            'model': health['model'], 'slots': slots, 'answer': '7', 'usage': response['usage'], 'gpu_pids': row['gpu_pids'],
            'listeners': row['listeners'], 'worker_groups': groups, 'warmed_expert_receipt': {k: fresh[0][k] for k in ('id', 'file_mb', 'file_blobs')}}


def transaction_live(rt, tx, *, owner=None):
    beat = rt.load(tx / 'heartbeat.json')
    rt.require(not (tx / 'failure.json').exists() and beat['passed'] and beat['transaction'] == tx.name
               and beat['policy'] == rt.picker_paging.POLICY_ID and beat['policy_sha256'] == rt.picker_paging.POLICY_DIGEST
               and rt.alive(beat['observer']) and beat['owner'] == (owner if owner is not None else rt.identity(os.getppid()))
               and beat['selection_ns'] <= time.monotonic_ns() <= beat['deadline_ns']
               and 0 <= time.monotonic() - beat['monotonic'] < 3, 'retained switch observer lost')
    return beat


def guard_live(rt, root):
    current = rt.armed(root); guard = rt.load(root / 'production-guard.json')
    rt.picker_paging.require_fresh(root.parent)
    rt.require(current.get('production_expected') and not (root / 'production-guard-failure.json').exists() and
               0 <= time.monotonic() - guard['last_sample_monotonic'] < 3, 'independent sampler lost or failed')
    return guard['baseline']


def native_windows(rt, previous=None, *, iq3=False):
    config = rt.load(rt.IQ3_CONFIG if iq3 else rt.FALLBACK_CONFIG)
    slug = rt.IQ3_SLUG if iq3 else 'qwen3-8-flash-q2_0-128k'
    paths = [Path(config['log']), rt.STATE / ('runtime/launch-' + slug + '.server.log')]
    observed = {}
    for path in paths:
        rt.require(not path.is_symlink() and path.resolve().is_relative_to(rt.STATE), 'unsafe native log path')
        with path.open('rb') as f:
            info = os.fstat(f.fileno()); prior = previous[str(path)] if previous is not None else None
            start = prior['end'] if prior else info.st_size
            origin = prior['origin'] if prior else start
            rt.require(prior is None or (info.st_dev,info.st_ino)==(prior['device'],prior['inode']), 'native log generation lost')
            rt.require(info.st_size >= start, 'native log truncated')
            f.seek(max(origin,start-1024))
            data = f.read(info.st_size - f.tell())
            text = data.decode('utf-8','replace')
            observed[str(path)] = {'device':info.st_dev,'inode':info.st_ino,'origin':origin,'start':start,'end':info.st_size,
                                   'fatal_or_recovery':bool(rt.FATAL.search(text) or rt.PRODUCTION_RECOVERY.search(text))}
    return observed


def assert_switch_lease(rt, *, owner_pid=None, retained=False):
    paths = [rt.APP / '.engine-state.switch.lock']
    if retained:
        paths.append(rt.sglang_evidence.BASE / '.next128-gpu-campaign.lock')
    needed = {(os.major(s.st_dev), os.minor(s.st_dev), s.st_ino) for s in (p.stat() for p in paths)}
    proc = os.getpid() if owner_pid is None else owner_pid; ancestors = set()
    while proc > 1 and proc not in ancestors:
        ancestors.add(proc)
        fields = Path(f'/proc/{proc}/stat').read_text().rsplit(')', 1)[1].split()
        proc = int(fields[1])
    for row in Path('/proc/locks').read_text().splitlines():
        fields = row.split()
        if len(fields) < 8 or fields[1:4] != ['FLOCK', 'ADVISORY', 'WRITE']:
            continue
        major, minor, inode = fields[5].split(':')
        if int(fields[4]) in ancestors:
            needed.discard((int(major, 16), int(minor, 16), int(inode)))
            if not needed:
                return
    raise rt.Blocked('required exclusive handoff lease not owned by handoff or ancestor')


def outgoing(rt, root, *, baseline=None, fallback=None, retained_root=None):
    assert_switch_lease(rt)
    base = guard_live(rt, root) if baseline is None else baseline
    units = (rt.LOCAL_UNIT,) if baseline is not None else ()
    row = collect(rt, units=units); old = engine_groups(rt, row)
    rt.require(not violations(row, base, warmed=bool(row['gpu_pids'])), 'pre-stop resources violated')
    if units:
        status = row['units'][rt.LOCAL_UNIT]
        if status.get('ActiveState') in ('active', 'failed'):
            selection = rt.selected_local_state()
            invocation = status.get('InvocationID', '')
            rt.require(retained_root and status.get('LoadState') == 'loaded' and status.get('Transient') == 'yes' and
                       re.fullmatch('[0-9a-f]{32}', invocation), 'unrecognized outgoing local service')
            launch = rt.load(retained_root / 'retained-switches' / selection['LOCAL_TRANSACTION'] / 'local-launched.json')
            rt.require(launch == {'invocation': invocation, 'model_id': selection['STRATA_PRESET'],
                                  'boot_id': row['boot_id']} and selection['LOCAL_BOOT_ID'] == row['boot_id'],
                       'outgoing local generation differs from selected launch')
        if status.get('ActiveState') == 'active':
            group = status.get('ControlGroup', '')
            rt.require(group.endswith('/' + rt.LOCAL_UNIT), 'unrecognized local control group')
            if row['listeners'] or selection.get('LOCAL_INVOCATION'):
                rt.require(local_owner(rt, row) == invocation and
                           selection.get('LOCAL_INVOCATION', invocation) == invocation, 'wrong outgoing local owner')
                rt.local_idle(selection['STRATA_PRESET'])
            else:
                # Only an explicit selection can release a failed, uncommitted
                # launch. With no listener an HTTP idle probe is impossible.
                rt.require(status.get('SubState') == 'running' and
                           all(g == group or g.startswith(group + '/') for g in old) and
                           row['groups'][group]['status'] == 'observed', 'unresolved failed local launch')
                connections = rt.command(['ss', '-Hnt', 'state', 'established',
                                          '( sport = :8080 or sport = :18080 )'], timeout=3)
                rt.require(not (connections.stdout.strip() or connections.stderr.strip()),
                           'connections remain on the failed local launch')
            # Require release of the complete service, even when it failed
            # before its first GPU allocation or listener.
            old[group] = row['groups'][group]['inode']
            rt.require(rt.unit_info(rt.LOCAL_UNIT).get('InvocationID') == invocation,
                       'local service changed during outgoing idle check')
        elif status.get('ActiveState') == 'failed':
            rt.require(status.get('MainPID') == '0' and not status.get('ControlGroup') and
                       not row['listeners'] and not row['gpu_pids'], 'failed local service still has owners')
            rt.atomic(root / 'failed-local-invocation', invocation + '\n')
        else:
            rt.require(status.get('ActiveState') == 'inactive' and not status.get('ControlGroup'),
                       'local service has not finished starting or stopping')
    if row['units'][rt.FALLBACK_UNIT].get('ActiveState') == 'active': check_idle_q2(rt, rt.saved_config(root) if fallback is None else rt.load(fallback))
    if row['units'][rt.IQ3_UNIT].get('ActiveState') == 'active':
        cfg = rt.iq3_config()
        rt.ready(cfg, timeout=3)
        check_idle_native(rt, cfg)
    if row['units'][rt.SGLANG_UNIT].get('ActiveState') == 'active':
        loads = rt.api(rt.load(rt.SGLANG_CONFIG), '/get_load', timeout=3)
        rt.require(loads and all(v['num_reqs'] == 0 and v['num_waiting_reqs'] == 0 for v in loads),
                   'noncampaign SGLang request in flight')
    if row['units'][rt.INFER_UNIT].get('ActiveState') == 'active':
        slots = rt.api(rt.saved_config(root) if fallback is None else rt.load(fallback), '/slots', timeout=3)
        rt.require(slots and all(v.get('is_processing') is False for v in slots), 'noncampaign llama.cpp request in flight')
    # The enclosing caller already owns the canonical exclusive switch lease.
    owners = [u for u in worker_units(rt, row) if row['units'][u].get('ControlGroup') and
              any(g == row['units'][u]['ControlGroup'] or g.startswith(row['units'][u]['ControlGroup'] + '/') for g in old)]
    path = root / 'outgoing-worker-groups.json'
    if old or not path.exists():
        rt.save(path, {'boot_id': row['boot_id'], 'groups': old, 'units': owners, 'observed': row['monotonic'],
                       'invocations': {u:row['units'][u]['InvocationID'] for u in owners},
                       'last_observation': observation_state(row)})
    rt.append(root / 'handoff-outgoing.jsonl', row)


def settle_count(count, clean):
    return count + 1 if clean else 0


def stopped_unit_time(rt, unit, old):
    if unit == rt.LOCAL_UNIT and rt.unit_info(unit).get('LoadState') == 'not-found':
        # A collected transient unit has no live timestamp properties; require
        # the same invocation-bound manager journal receipt as an unloaded unit.
        value = '0'
    else:
        value = rt.systemctl('show', unit, '-p', 'InactiveEnterTimestampMonotonic', '--value').stdout.strip()
    if int(value) == 0:
        # An inactive, disabled user unit can be unloaded immediately. Its
        # manager-authored stop receipt still identifies the exact invocation.
        import json
        invocation = old['invocations'][unit]
        rt.require(re.fullmatch('[a-f0-9]{32}',invocation), 'missing outgoing invocation')
        rt.require(rt.unit_info(unit).get('ActiveState') == 'inactive', 'service not stopped')
        uid = str(os.getuid())
        result = rt.command(['journalctl','--user','--no-pager','-o','json','-n','2',
                             '_BOOT_ID='+old['boot_id'].replace('-',''), '_COMM=systemd', '_UID='+uid,
                             'MESSAGE_ID=9d1aaa27d60140bd96365438aad20286', 'USER_UNIT='+unit,
                             'USER_INVOCATION_ID='+invocation],timeout=3)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        rt.require(len(rows)==1 and rows[0]['_SYSTEMD_UNIT']=='user@'+uid+'.service' and
                   rows[0]['_SYSTEMD_USER_UNIT']=='init.scope','unverified stop receipt')
        value = rows[0]['__MONOTONIC_TIMESTAMP']
    stopped = int(value) / 1_000_000
    rt.require(old['observed'] <= stopped <= time.monotonic(), 'service stop timestamp missing or stale')
    return stopped


def barrier(rt, root, *, baseline=None):
    assert_switch_lease(rt)
    old = rt.load(root / 'outgoing-worker-groups.json'); count = 0; stop = time.monotonic()
    # Start at actual systemd stop completion, not at a later quiet-port check.
    for unit in old['units']:
        stop = min(stop, stopped_unit_time(rt, unit, old))
    deadline = stop + 30
    previous = old['last_observation']
    while time.monotonic() < deadline:
        tick = time.monotonic(); base = guard_live(rt, root) if baseline is None else baseline
        if baseline is not None: transaction_live(rt, root)
        row = collect(rt, previous=previous, units=(rt.LOCAL_UNIT,) if baseline is not None else ())
        previous = observation_state(row)
        failures = violations(row, base, warmed=False)
        if failures:
            if baseline is None: rt.production_guard_failure(root, failures, row)
            raise rt.ResourceFailure('settle resources failed')
        rt.require(row['boot_id'] == old['boot_id'], 'old worker boot changed')
        groups = {name: group_stat(name, None) for name in old['groups']}
        rt.require(all(v['status'] == 'gone' or (v['status'] == 'observed' and v['inode'] == old['groups'][name])
                       for name, v in groups.items()), 'outgoing cgroup generation or evidence lost')
        empty = all(stat['status'] == 'gone' or stat['populated'] == 0 for stat in groups.values())
        clean = empty and not row['listeners'] and not row['gpu_pids'] and row['mem_available_bytes'] >= 52 * GIB
        count = settle_count(count, clean)
        rt.append(root / 'settle.jsonl', dict(row, old_worker_groups=groups, consecutive=count, stop_monotonic=stop))
        if count >= 10 and time.monotonic() <= deadline:
            if baseline is None: guard_live(rt, root)
            else: transaction_live(rt, root)
            return
        time.sleep(max(0, tick + 1 - time.monotonic()))
    if baseline is None: rt.production_guard_failure(root, ['unstable_release_after_30s'])
    raise rt.ResourceFailure('release not stable within 30s; no second admission attempt')
