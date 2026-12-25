"""Read-only observer, leases and explicit picker selections for the coding CPU benchmark.

Only the owning coordinator calls this module. No model request is retried. Receipts
contain whitelisted metadata, never credentials, raw model info, log lines or argv.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import socket
import stat
import subprocess
import threading
import time

from coding_cpu_accept import AcceptEvidence
from coding_cpu_router_evidence import RouterEvidence
from picker_paging import Paging, POLICY_DIGEST, POLICY_ID

SC, IQ = 'sglang-quality', 'strata-iq3'
ACCEPT = 'iq3-accept-qual'


def engine_unit(preset):
    return 'picker-local.service' if preset == ACCEPT else preset+'.service'


MODELS = {SC: 'Qwen3.8-27B-EXL3-SC-4.00bpw-H5', IQ: 'qwen3.8-flash-next-iq3_xxs'}
MODELS[ACCEPT] = MODELS[IQ]
IQ_NAME = 'Qwen3.8-Flash-IQ3_XXS-128K'
IQ_SLUG = 'qwen3-8-flash-iq3_xxs-128k'
ROUTER = 'infer-context-router.service'
UNITS = (ROUTER, SC+'.service', IQ+'.service', 'strata-flash.service', 'infer-qwen.service',
         'strata-quality.service', 'picker-local.service')
BASE = Path(os.environ['INFER_DATA_DIR']) / 'inference-skill-20261117'
SEALED = BASE/'picker-qual-bounded-v2/public-acceptance'
TERMINALS = SEALED/'retained-switches'
APP = Path.home() / 'app/infer-server'
STATE = Path.home()/'.local/state/strata'
CFG = Path.home()/'.config/strata'
SC_CFG = CFG/'sglang-quality.json'
IQ_CFG = STATE/'launch'/(IQ_SLUG+'.json')
IQ_PRESET = CFG/'launch-presets'/(IQ_SLUG+'.json')
CG = Path('/sys/fs/cgroup')
BOOT = Path('/proc/sys/kernel/random/boot_id')
LOCKS = (BASE/'.next128-gpu-campaign.lock', APP/'.engine-state.switch.lock')
FLAGS = re.compile(rb'sending the request again once|non[- ]?finite|recovery|CUDA.*out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaMalloc.*fail|fatal.*alloc|allocation.*fail|retract requests|KV cache is full', re.I)
POST = re.compile(rb'"POST ([^ "?]+)(?:\?[^ "]*)? HTTP/')
NS = 1_000_000_000


class GuardError(RuntimeError):
    pass


def need(ok, reason):
    if not ok:
        raise GuardError(reason)


def cmd(*args, timeout=5, accepted=(0,)):
    p = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    # stderr can contain a bearer, systemd environment, or an entire failed request.
    need(p.returncode in accepted, f'{Path(args[0]).name} failed (status {p.returncode})')
    return p.stdout


def nums(p):
    return {k: int(v) for k, v in (s.split() for s in p.read_text().splitlines())}


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def procstat(pid):
    f = Path(f'/proc/{pid}/stat').read_bytes().rsplit(b') ', 1)[1].split()
    return int(f[19]), int(f[11])+int(f[12])


def cgpath(name):
    need(isinstance(name, str) and name.startswith('/') and '..' not in name.split('/'), 'invalid cgroup name')
    return CG/name.lstrip('/')


def pidgroup(pid):
    names = [s[3:] for s in Path(f'/proc/{pid}/cgroup').read_text().splitlines() if s.startswith('0::/')]
    need(len(names) == 1, 'missing process cgroup')
    return names[0]


def inside(group, parent):
    return bool(parent) and (group == parent or group.startswith(parent+'/'))


def units(*names):
    attrs = 'Id,LoadState,ActiveState,SubState,InvocationID,ControlGroup,UnitFileState,FragmentPath,MainPID'
    # show may return EXIT_UNKNOWN for an intentionally absent optional unit;
    # require all IDs and their explicit LoadState regardless of exit status.
    text = cmd('systemctl', '--user', 'show', '--all', '--property='+attrs, *names, accepted=(0, 4))
    out = {}
    for para in text.strip().split('\n\n'):
        u = dict(line.split('=', 1) for line in para.splitlines() if '=' in line)
        out[u['Id']] = u
    need(set(out) == set(names), 'incomplete systemd inventory')
    return out


def binding(u):
    name = u['Id']
    need(u['LoadState'] == 'loaded' and u['ActiveState'] == 'active' and
         re.fullmatch('[0-9a-f]{32}', u['InvocationID']) and u['ControlGroup'].endswith('/'+name),
         'inactive or unidentified service: '+name)
    p = cgpath(u['ControlGroup'])
    return {'unit': name, 'group': u['ControlGroup'], 'invocation': u['InvocationID'], 'inode': p.stat().st_ino}


def boot_config():
    names = set(UNITS)
    links = {str(p): os.readlink(p) for root in (Path.home()/'.config/systemd/user',
             Path('/run/user')/str(os.getuid())/'systemd/user', Path('/etc/systemd/user'))
             for pattern in ('*.wants/*', '*.requires/*', '*.upholds/*') for p in root.glob(pattern)
             if p.name in names and p.is_symlink()}
    info = units(*UNITS)
    return {'links': links, 'enablement': {n: v['UnitFileState'] or v['LoadState'] for n, v in info.items()}}


def logpaths(preset):
    if preset == SC:
        return [STATE/'sglang-quality.engine.log']
    return [Path(load(IQ_CFG)['log']), STATE/'runtime'/('launch-'+IQ_SLUG+'.server.log')]


class LogSpan:
    """Incrementally hash only a verified invocation's file window; never save its contents."""
    def __init__(self, path, directory=STATE):
        need(not path.is_symlink() and path.resolve(strict=True).is_relative_to(directory), 'unexpected engine log path')
        st = path.stat()
        need(stat.S_ISREG(st.st_mode), 'engine log is not regular')
        self.path, self.identity = path, (st.st_dev, st.st_ino)
        self.start = self.end = st.st_size
        self.digest = hashlib.sha256()
        self.tail = b''
        self.posts = 0

    def read(self):
        with self.path.open('rb') as f:
            st = os.fstat(f.fileno())
            need((st.st_dev, st.st_ino) == self.identity and self.end <= st.st_size,
                 'service log generation changed or truncated')
            f.seek(self.end)
            while f.tell() < st.st_size:
                data = f.read(min(65536, st.st_size-f.tell()))
                need(data, 'service log short read')
                self.digest.update(data)
                joined = self.tail + data
                need(not FLAGS.search(joined), 'service log shows retry/allocation/recovery')
                for m in POST.finditer(joined):
                    if m.end() > len(self.tail):
                        need(m[1] == b'/v1/chat/completions', 'unowned POST in service log')
                        self.posts += 1
                self.tail = joined[-256:]
            self.end = st.st_size
        return dict(path=str(self.path), inode=self.identity[1], start=self.start, end=self.end,
                    sha256=self.digest.hexdigest(), posts=self.posts)


def inventory_terminals():
    need(TERMINALS.is_dir(), 'missing retained switches directory')
    return {p.parent.name: sha(p) for p in sorted(TERMINALS.glob('*/terminal.json'))}


def clean_slots(rows):
    need(isinstance(rows, list) and len(rows) == 3 and {s.get('id') for s in rows} == {0, 1, 2}
         and all(type(s['id']) is int and s.get('n_ctx') == 131072 and
                 type(s.get('is_processing')) is bool for s in rows), 'slot identity/count/context lost')
    return [{k: s[k] for k in ('id', 'n_ctx', 'is_processing', 'n_past', 'n_decoded', 'n_prompt_tokens',
                                'n_generated', 'n_tokens', 'tokens_evaluated', 'tokens_predicted')
             if k in s and type(s[k]) in (int, bool)} for s in rows]


def receipt(preset, inv, boot, names):
    matches = []
    for name in names:
        p = TERMINALS/name/'terminal.json'
        d = load(p)
        r = d.get('incoming') or {}
        if d.get('target') != {SC:'sglang', IQ:'iq3', ACCEPT:ACCEPT}[preset] or r.get('invocation') != inv:
            continue
        need(d.get('passed') is True and d.get('errors') == [] and d.get('transaction') == name and
             d.get('policy') == POLICY_ID and d.get('policy_sha256') == POLICY_DIGEST and
             d['paging']['violations'] == [] and r.get('passed') is True and r['boot_id'] == boot,
             'retained terminal did not establish a passing generation')
        if preset == SC:
            need(r.get('model_id') == MODELS[SC] and r.get('context') == 131072 and
                 r.get('max_running_requests') == 1 and r.get('physical_pool_cap') == 139264 and
                 r.get('warmup_performed') is True and r.get('answer') == '42' and r.get('finish_reason') == 'stop',
                 'SC4 retained logical/physical recipe or warmup mismatch')
        else:
            need(r.get('model') == MODELS[IQ] and r.get('answer') == '7' and
                 not any(s['is_processing'] for s in clean_slots(r['slots'])), 'IQ3 retained slot recipe mismatch')
            if preset == ACCEPT:
                from coding_cpu_loaded import CANDIDATE_SHA
                need(r['model_id'] == ACCEPT and r['revision'] == CANDIDATE_SHA and r['finish_reason'] == 'stop'
                     and r['native_after'] - r['native_before'] == 1, 'invalid private loaded terminal')
        matches.append(dict(path=str(p), transaction=name, sha256=sha(p), invocation=inv, boot=boot,
                            preset=preset, passed=True, selection_ns=d.get('selection_ns'), monotonic=d['monotonic']))
    need(len(matches) == 1, 'missing or ambiguous retained terminal for current boot/invocation')
    return matches[0]


@contextmanager
def locks(shared_switch=True):
    data_dir = Path(os.environ['INFER_DATA_DIR'])
    manager = dict(line.split('=', 1) for line in cmd('systemctl', '--user', 'show-environment').splitlines() if '=' in line)
    manager_dir = Path(manager.get('INFER_DATA_DIR', ''))
    need(data_dir.is_absolute() and manager_dir.is_absolute()
         and data_dir.resolve(strict=True) == manager_dir.resolve(strict=True)
         and data_dir.is_dir(), 'shared data directory differs from systemd user manager')
    with ExitStack() as stack:
        for i, p in enumerate(LOCKS):
            fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            stack.callback(os.close, fd)
            need(stat.S_ISREG(os.fstat(fd).st_mode), 'nonregular measurement lock')
            try:
                fcntl.flock(fd, (fcntl.LOCK_SH if i and shared_switch else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            except BlockingIOError:
                raise GuardError('another coordinator, switch or request holds '+p.name) from None
            need(os.path.samestat(p.stat(), os.fstat(fd)), 'measurement lock was replaced')
        yield


_PORTS = (8090, 8080, 18080)
_SOCKET_PROC = Path('/proc')
_SS_STATES = ('LISTEN', 'ESTAB', 'SYN-SENT', 'SYN-RECV')
# Same complete tuple grammar as the deployed listener handoff. A PID-looking
# fragment in a comm or a broken users: list is never a candidate for recovery.
_OWNER = r'\("[^"\\(),\x00-\x1f]*",pid=([1-9][0-9]*),fd=([0-9]+)\)'
_SS_META = re.compile(r'(?:users:\((?P<owners>'+_OWNER+'(?:,'+_OWNER+r')*)\)\s+)?'
                      r'(?:uid:(?P<uid>[0-9]+)\s+)?ino:(?P<inode>[0-9]+)\s+'
                      r'sk:(?P<cookie>[0-9A-Fa-f]+)(?P<extra>(?:\s+.*)?)')


def _addr(v):
    host, port = v.rsplit(':', 1)
    host = host.strip('[]')
    return (None if host == '*' else ipaddress.ip_address(host), None if port == '*' else int(port))


def _ip(host):
    return (host.ipv4_mapped or host) if isinstance(host, ipaddress.IPv6Address) else host


@dataclass(frozen=True)
class _Socket:
    state: str
    local: tuple
    peer: tuple
    owners: tuple  # Exact (pid, fd) pairs, never guessed from a partial list.
    inode: int | None
    cookie: int | None
    uid: int | None
    group: str | None
    evidence: str

    @property
    def key(self):
        return tuple((_ip(host), port) for host, port in (self.local, self.peer))

    @property
    def port(self):
        return self.local[1] if self.local[1] in _PORTS else self.peer[1]

    @property
    def role(self):
        service = {8090: 'picker', 8080: 'backend', 18080: 'side'}.get(self.port, 'unknown')
        return service+'_'+('listener' if self.state == 'LISTEN' else
                            'accepted' if self.local[1] == self.port else 'client')


def _socket_number(meta, key, digits, base):
    # Retain unambiguous numeric diagnostics even for a malformed owner list.
    values = re.findall(r'(?:^|\s)'+key+r':('+digits+r')(?=\s|$)', meta)
    return int(values[0], base) if len(values) == 1 else None


def sockets(*, listener=None, pair=None, capture=None):
    if listener is not None:
        query = (f'( sport = :{listener} )',)
    elif pair:
        a, b = pair
        query = (f'( ( sport = :{a} and dport = :{b} ) or ( sport = :{b} and dport = :{a} ) )',)
    else:
        query = ('( sport = :8090 or dport = :8090 or sport = :8080 or dport = :8080 or sport = :18080 or dport = :18080 )',)
    out = []
    dump = cmd('ss', '-HlntpeO' if listener is not None else '-HantpeO', *query)
    if capture is not None:
        capture.append(dump)  # Only for same-census failure diagnosis. Never persist raw ss text.
    for raw in dump.splitlines():
        fields = re.sub(r'^\s*tcp\s+', '', raw, count=1).split(None, 5)
        need(len(fields) >= 5, 'incomplete TCP inventory')
        state = fields[0]
        if state not in _SS_STATES:
            continue
        local, peer = map(_addr, fields[3:5])
        meta = fields[5] if len(fields) == 6 else ''
        m = _SS_META.fullmatch(meta)
        groups = [v[7:] for v in meta.split() if v.startswith('cgroup:')]
        valid = (m and meta.count('users:') == bool(m['owners']) and meta.count('uid:') == bool(m['uid']) and
                 len(groups) <= 1 and (not groups or groups[0].startswith('/')) and
                 all(meta.count(k) == 1 for k in ('ino:', 'sk:')))
        owners = tuple((int(p), int(f)) for p, f in re.findall(_OWNER, m['owners'] or '')) if m else ()
        inode = int(m['inode']) if valid else _socket_number(meta, 'ino', '[0-9]+', 10)
        cookie = int(m['cookie'], 16) if valid else _socket_number(meta, 'sk', '[0-9A-Fa-f]+', 16)
        out.append(_Socket(state, local, peer, owners, inode, cookie, int(m['uid'] or 0) if m else None,
                           groups[0] if len(groups) == 1 else None,
                           ('reported' if owners else 'absent') if valid else 'malformed'))
    return out


def closing_reverse_states(dump, row):
    """Return teardown states for the reverse tuple in this dump, never ownership."""
    states = set()
    for raw in dump.splitlines():
        fields = re.sub(r'^\s*tcp\s+', '', raw, count=1).split(None, 5)
        if len(fields) < 5 or fields[0] not in ('FIN-WAIT-1', 'FIN-WAIT-2', 'CLOSE-WAIT', 'CLOSING', 'LAST-ACK', 'TIME-WAIT'):
            continue
        if tuple((_ip(h), p) for h, p in map(_addr, fields[3:5])) == row.key[::-1]:
            states.add(fields[0])
    return sorted(states)


def destroy_diagnostic(batch, row):
    monitor = batch['destroy_monitor']
    monitor.drain()
    detail = monitor.describe(row)
    rev = detail['reverse_tuple_only']
    detail['reverse_cookie_source'] = None
    if rev is not None and all(str(h) == '127.0.0.1' for h, _ in row.key):
        # A cookie identifies the destroyed socket, not an ESTAB peer in the census.
        key = (row.peer[1], row.local[1], rev['cookie'])
        sources = [label for leg, label in batch['source_cookies'] if leg == key]
        if len(set(sources)) == 1:
            detail['reverse_cookie_source'] = sources[0]
    return detail


def _socket_members(group):
    # Traverse just this unit's subtree. Unlike glob, do not suppress an
    # inaccessible or disappearing sub-cgroup and silently narrow the search.
    pending, pids = [cgpath(group)], set()
    while pending:
        path = pending.pop()
        pids.update(map(int, (path/'cgroup.procs').read_text().split()))
        with os.scandir(path) as entries:
            pending.extend(Path(e.path) for e in entries if e.is_dir(follow_symlinks=False))
    return pids


def _router_source(u, router):
    pid = int(u['MainPID'])
    need(pid > 1 and binding(u) == router, 'unidentified router evidence source')
    ticks = procstat(pid)[0]
    p = _SOCKET_PROC/str(pid)
    group = pidgroup(pid)
    need(p.stat().st_uid == os.getuid() and inside(group, router['group']) and
         os.readlink(p/'ns/net') == os.readlink(_SOCKET_PROC/'self/ns/net') and
         procstat(pid)[0] == ticks, 'router process identity changed')
    return pid, ticks, group


class _ReportedFDMismatch(GuardError):
    pass


def _socket_fds(pid, inode, reported):
    path = _SOCKET_PROC/str(pid)/'fd'
    target = f'socket:[{inode}]'
    if reported:
        if not all(os.readlink(path/str(fd)) == target for fd in reported):
            raise _ReportedFDMismatch('reported FD does not identify socket')
        return True
    with os.scandir(path) as entries:
        return any(os.readlink(e.path) == target for e in entries)


class BackendAcceptObserver(AcceptEvidence):
    """Passive observer pinned to the actual IQ3 listener, not the unit's MainPID."""
    def __init__(self, engine, directory=None):
        self.engine = dict(engine)
        self._binding()
        rows = sockets(listener=8080)
        need(len(rows) == 1, 'ambiguous backend evidence listener')
        r, = rows
        need(r.state == 'LISTEN' and r.local[1] == 8080 and r.evidence == 'reported' and
             len(r.owners) == 1 and r.uid == os.getuid() and r.inode and r.cookie and
             (r.group is None or inside(r.group, self.engine['group'])), 'unidentified backend evidence listener')
        (pid, _), = r.owners
        self.listener = r
        self.source = (pid, procstat(pid)[0], pidgroup(pid))
        self.netns = os.readlink(_SOCKET_PROC/'self/ns/net')
        self.check_source()
        self._binding()
        super().__init__(pid, engine['invocation'], directory)

    def _binding(self):
        unit = self.engine['unit']
        need(self.engine == binding(units(unit)[unit]), 'backend evidence invocation changed')

    def check_source(self):
        pid, ticks, group = self.source
        p = _SOCKET_PROC/str(pid)
        need(p.stat().st_uid == os.getuid() and pidgroup(pid) == group and inside(group, self.engine['group']) and
             self.netns == os.readlink(p/'ns/net') == os.readlink(_SOCKET_PROC/'self/ns/net') and
             _socket_fds(pid, self.listener.inode, [self.listener.owners[0][1]]) and
             procstat(pid)[0] == ticks, 'backend evidence listener process changed')

    def collect(self, since_ns, *, bound=None):
        # Campaign already checks both unit bindings around the complete census.
        # Standalone passive callers get an equivalent generation bracket here.
        if bound is None:
            self._binding()
        else:
            need(bound == self.engine, 'backend evidence invocation changed')
        self.check_source()
        super().collect(since_ns)
        self.check_source()
        if bound is None:
            self._binding()


class _SocketSample:
    """One ss inventory; exact FD matches and generation brackets for absent owners."""

    def __init__(self, guard, primary, idle, router_only):
        self.guard, self.primary, self.idle, self.router_only = guard, primary, idle, router_only
        self.moving = None if router_only else guard.transition
        self.start = time.monotonic_ns()
        self.row = None
        self.peers = {}
        self.confirm_keys = None
        self.proven = {}
        self.port = 8090 if router_only else None
        self.receiver = None
        self.accept_receiver = None
        self.accept_pending = {}
        self.pending = {}
        self.worker_matches = self.worker_fd_only = 0
        self.batch = guard.batch
        self.destroy = self.batch.get('destroy_monitor') if self.batch and not (idle or router_only or self.moving) else None
        self.captured = [] if self.destroy is not None else None
        if (guard.instrumented and guard.expected_entry is None and not (idle or router_only or self.moving or guard.warming) and
                guard.admitted and guard.leased and self.batch and self.batch['arm'] in ('C', 'D') and
                guard.iq_generation(primary) and
                guard.router == guard.original['router']):
            self.receiver = guard.router_evidence
            if guard.qualification:
                self.accept_receiver = self.batch.get('accept_monitor')

    def evidence(self):
        r = self.row
        return dict(start_ns=self.start, end_ns=time.monotonic_ns(), role=r.role if r else 'inventory',
                    port=r.port if r else self.port, state=r.state if r else None,
                    local_loopback=bool(r and _ip(r.local[0]) and _ip(r.local[0]).is_loopback),
                    peer_loopback=bool(r and _ip(r.peer[0]) and _ip(r.peer[0]).is_loopback),
                    reverse_row_present=bool(r and r.state != 'LISTEN' and r.key[::-1] in
                                             (self.peers if self.confirm_keys is None else self.confirm_keys)),
                    inode=r.inode if r else None, cookie=r.cookie if r else None,
                    pids=sorted({p for p, _ in r.owners} | set(self.proven.get(r, ()))) if r else [],
                    owner_evidence=r.evidence if r else None)

    def bindings(self):
        g = self.guard
        names = [ROUTER]
        if self.moving:
            names.extend(engine_unit(p) for p in self.moving)
        elif self.primary:
            names.append(self.primary['unit'])
        info = units(*names)
        result = {}
        for name, u in info.items():
            if self.moving and name != ROUTER:
                if not u['ControlGroup']:
                    continue
                # systemd readiness workers may own sockets before active/running.
                need(u['LoadState'] == 'loaded' and u['ActiveState'] in ('activating', 'active', 'deactivating')
                     and re.fullmatch('[0-9a-f]{32}', u['InvocationID']) and u['ControlGroup'].endswith('/'+name),
                     'unidentified switching service')
                result[name] = dict(unit=name, group=u['ControlGroup'], invocation=u['InvocationID'],
                                    inode=cgpath(u['ControlGroup']).stat().st_ino)
            else:
                result[name] = binding(u)
        need((self.router_only or result[ROUTER] == g.router) and
             (not self.primary or self.moving or result[self.primary['unit']] == self.primary),
             'socket unit generation differs from expected')
        if self.receiver is not None:
            need(_router_source(info[ROUTER], result[ROUTER]) == g.router_source,
                 'router evidence source differs from entry process')
        if self.accept_receiver is not None:
            self.accept_receiver.check_source()
        return result

    def identity(self, pid, groups, known):
        ticks = procstat(pid)[0]
        group = pidgroup(pid)
        need(os.readlink(_SOCKET_PROC/str(pid)/'ns/net') == self.netns, 'owner network namespace differs')
        if pid in known:
            need(ticks == known[pid], 'client PID generation changed')
        else:
            need(sum(inside(group, g) for g in groups) == 1, 'socket owner outside allowed role')
        return ticks, group

    @staticmethod
    def _ipv4_leg(r):
        return r.state == 'ESTAB' and all(isinstance(h, ipaddress.IPv4Address) and h.is_loopback
                                          for h, _ in (r.local, r.peer))

    def _stale_fd(self, r, pid, identity):
        # Not an owner discovery mechanism. Only one explicitly reported
        # endpoint FD may be supplemented by its own producer's evidence.
        if (self.accept_receiver is not None and r.role == 'backend_accepted' and self._literal_leg(r) and
                r.evidence == 'reported' and len(r.owners) == 1 and (pid, *identity) == self.accept_receiver.source):
            leg = (r.local[1], r.peer[1], r.owners[0][1], r.inode, r.cookie)
            proof = self.accept_receiver.take(leg)
            need(proof is not None, 'stale backend FD without matching authenticated accept')
            need(self.batch['start_ns'] <= proof.at_ns <= proof.received_ns <= self.start,
                 'backend accept outside measurement sample')
            self.accept_pending[r] = proof
            return True
        if (self.receiver is None or r.role != 'backend_client' or not self._ipv4_leg(r) or
                r.evidence != 'reported' or len(r.owners) != 1 or (pid, *identity) != self.guard.router_source):
            return False
        up = (r.local[1], r.peer[1], r.owners[0][1], r.inode, r.cookie)
        proof = self.receiver.take(pid, self.guard.router['invocation'], self.primary['invocation'], up)
        need(proof is not None, 'stale router FD without matching authenticated receipt')
        need(self.batch['start_ns'] <= proof.at_ns <= proof.received_ns <= self.start,
             'router receipt outside measurement sample')
        self.pending[r] = proof
        return True

    @staticmethod
    def _literal_leg(r):
        return r.state == 'ESTAB' and all(str(h) == '127.0.0.1' for h, _ in (r.local, r.peer))

    def _verify_route(self, up, proof, accept=None):
        g = self.guard
        pid, ticks, group = g.router_source
        self.row = up
        # Join both directions, not just a PID or an ephemeral port. The
        # ordinary FD/role/reverse checks have already run on *every* row.
        down = [r for r in self.peers.values() if self._ipv4_leg(r) and r.role == 'picker_accepted' and
                r.owners == ((pid, proof.down[2]),) and (r.local[1], r.peer[1], r.inode, r.cookie) ==
                (proof.down[0], proof.down[1], proof.down[3], proof.down[4]) and
                self.proven[r] == {pid: (ticks, group)}]
        need(len(down) == 1, 'router receipt lacks exact accepted picker socket')
        client = self.peers[down[0].key[::-1]]
        server = self.peers[up.key[::-1]]
        need(client.state == server.state == 'ESTAB' and client.role == 'picker_client' and
             server.role == 'backend_accepted' and len(self.proven[client]) == 1 and self.proven[server] and
             all(inside(gr, self.primary['group']) for _, gr in self.proven[server].values()),
             'router receipt lacks attributed worker/backend reverse legs')
        worker, = self.proven[client]
        identity = self.proven[client][worker]
        if accept is not None:
            # This exception is solely for a reported accepted FD. No missing
            # owners, peer reconstruction or independent second ss inventory.
            need(all(self._literal_leg(r) and r.evidence == 'reported' and len(r.owners) == 1
                     for r in (up, server, down[0], client)), 'backend accept lacks four reported route legs')
            source = self.accept_receiver.source
            need(self.proven.get(self.accept_receiver.listener) == {source[0]: source[1:]},
                 'backend accept lacks pinned listener in census')
            need(sum(bool(set(server.owners) & set(r.owners)) for r in self.proven) == 1 and
                 sum(r.cookie == server.cookie for r in self.proven) == 1 and
                 sum(r.inode == server.inode for r in self.proven) == 1, 'ambiguous backend accept identity')
        need(worker != os.getpid() and g.batch is self.batch and g.workers.get(worker) == identity[0] and
             self.identity(worker, [], {worker: identity[0]}) == identity,
             'router receipt has no matching live worker')
        attributed_ns = time.monotonic_ns()
        with g.mu:
            first = proof.at_ns if accept is None else min(proof.at_ns, accept.at_ns)
            grants = [w for w in self.batch['windows'] if w['pid'] == worker and w['open_ns'] <= first and
                      (w['close_ns'] is None or w['close_ns'] >= attributed_ns)]
        need(len(grants) == 1, 'router receipt and sample not covered by one worker grant')
        w = grants[0]
        if accept is not None:
            need(w.get('start_ticks') == identity[0] and w.get('connected') and
                 w['connected']['ack_ns'] <= first, 'backend accept lacks matching connected worker grant')
            g._match_worker_leg(w['connected'], dict(local_port=client.local[1], peer_port=client.peer[1],
                                fd=client.owners[0][1], inode=client.inode, cookie=client.cookie))
        return dict(router_pid=pid, router_start_ticks=ticks, worker_pid=worker, worker_start_ticks=identity[0],
                    grant_open_ns=w['open_ns'], grant_id=w.get('grant_id'), receipt_at_ns=proof.at_ns, received_ns=proof.received_ns,
                    snapshot_end_ns=self.snapshot_end, attributed_ns=attributed_ns, up=proof.up, down=proof.down,
                    purpose=proof.purpose, router_invocation=g.router['invocation'], generation=self.primary['invocation'])

    def owners(self, r, bound, windows):
        g = self.guard
        groups, known = [], {}
        if r.local[1] in _PORTS:
            groups = [v['group'] for name, v in bound.items() if (name == ROUTER) == (r.port == 8090)]
        else:
            if not self.idle or self.moving:
                known[os.getpid()] = g.self_start
            if r.port == 8090 and not self.idle:
                known.update((pid, g.workers[pid]) for pid in windows)
            if r.port == 8080:
                if self.moving and r.owners:
                    if g.loaded_accept and g.campaign_switch_active:
                        from coding_cpu_loaded import control_descendant
                        for pid, _ in r.owners:
                            ticks = control_descendant(pid, g.self_start)
                            if ticks is not None:
                                known[pid] = ticks
                    groups = [v['group'] for v in bound.values()]
                elif not self.idle and (windows or g.warming):
                    groups = [bound[ROUTER]['group']]
        if r.owners:
            candidates = {pid for pid, _ in r.owners}
        else:
            candidates = set(known)
            for group in groups:
                candidates.update(_socket_members(group))
        matched = {}
        self.proven[r] = matched
        for pid in sorted(candidates):
            before = self.identity(pid, groups, known)
            fds = [fd for p, fd in r.owners if p == pid]
            try:
                found = _socket_fds(pid, r.inode, fds)
            except (FileNotFoundError, _ReportedFDMismatch):
                if not self._stale_fd(r, pid, before):
                    raise
                found = True
            if found:
                need(r.group is None or (pid in known and r.group == before[1]) or
                     any(inside(before[1], unit) and inside(r.group, unit) for unit in groups),
                     'socket and process cgroup disagree')
                matched[pid] = before
            need(before == self.identity(pid, groups, known), 'socket owner changed during FD lookup')
        need(matched, 'no allowed process holds socket inode')

    def check_row(self, r):
        self.row = r
        need(r.evidence != 'malformed', 'malformed socket owner evidence')
        need(r.inode and r.cookie and r.uid == os.getuid(), 'socket inode, cookie or UID not attributable')
        need(r.port in (8080, 8090) and r.local[1] and not (r.local[1] in _PORTS and r.peer[1] in _PORTS),
             'unexpected side socket or ambiguous socket role')
        if r.state != 'LISTEN':
            need(all(_ip(h) and _ip(h).is_loopback for h, _ in (r.local, r.peer)),
                 'non-loopback socket client')
            need(r.key[::-1] in self.peers, 'missing reverse socket row')

    def confirm(self, rows, absent):
        # Query only implicated listener ports or both legs of an implicated
        # connection. A vanished row is a failure, not a reason to forget it.
        checked = set()
        for r in absent:
            self.row = r
            listener = r.state == 'LISTEN'
            scope = r.port if listener else tuple(sorted((r.local[1], r.peer[1])))
            if scope in checked:
                continue
            checked.add(scope)
            if listener:
                expected = [x for x in rows if x.state == 'LISTEN' and x.port == scope]
                again = sockets(listener=scope)
            else:
                expected = [x for x in rows if x.state != 'LISTEN' and
                            tuple(sorted((x.local[1], x.peer[1]))) == scope]
                again = sockets(pair=scope)
            def token(x):
                return (x.state, x.local, x.peer, x.inode, x.cookie, x.uid, x.group)
            previous = {token(x): x for x in expected}
            self.confirm_keys = {x.key for x in again if x.state != 'LISTEN'}
            observed = {token(x) for x in again}
            for key, original in previous.items():
                self.row = original
                need(key in observed, 'socket or reverse leg vanished or changed generation')
            need(len(again) == len(previous), 'extra socket in confirmation scope')
            for x in again:
                self.check_row(x)
                matches = self.proven[previous[token(x)]]
                for pid, identity in matches.items():
                    need((procstat(pid)[0], pidgroup(pid)) == identity and
                         os.readlink(_SOCKET_PROC/str(pid)/'ns/net') == self.netns,
                         'socket owner changed during confirmation')
                if x.owners:
                    need({pid for pid, _ in x.owners} == matches.keys(),
                         'conflicting owners in confirming socket snapshot')
                    for pid in matches:
                        _socket_fds(pid, x.inode, [fd for p, fd in x.owners if p == pid])
            self.confirm_keys = None

    def observe(self):
        bound = self.bindings()
        self.netns = os.readlink(_SOCKET_PROC/'self/ns/net')
        if self.accept_receiver is not None:
            self.accept_receiver.collect(self.batch['start_ns'], bound=bound[self.primary['unit']])
        if self.receiver is not None:
            received = self.receiver.received
            self.receiver.collect(self.guard.router_source[0], bound[ROUTER]['invocation'], self.primary['invocation'],
                                  self.batch['start_ns'], candidate=self.guard.loaded_accept)
            if self.receiver.received != received:
                self.guard._event('router_evidence_received', received=self.receiver.received,
                                  router_invocation=bound[ROUTER]['invocation'], generation=self.primary['invocation'])
            if self.destroy is not None:
                for receipt in self.receiver.records.values():
                    self.batch['source_cookies'].append(((receipt.up[0], receipt.up[1], receipt.up[4]), 'router'))
        if self.destroy is not None:
            self.destroy.drain()
        self.start = time.monotonic_ns()
        if self.captured is not None:
            rows = sockets(capture=self.captured)
        else:
            rows = sockets(listener=8090) if self.router_only else sockets()
        end = time.monotonic_ns()
        self.snapshot_end = end
        windows = self.guard._windows(self.start, end)
        for r in rows:
            self.row = r
            if r.state != 'LISTEN':
                need(r.key not in self.peers, 'ambiguous reverse socket rows')
                self.peers[r.key] = r
        for r in rows:
            self.check_row(r)
            self.owners(r, bound, windows)
        absent = [r for r in rows if not r.owners]
        if absent:
            self.confirm(rows, absent)
        # Recheck all bindings surrounding the FD evidence. For a missing
        # owner, also require the *same* grant to cover the complete bracket.
        need(self.bindings() == bound, 'socket unit changed during attribution')
        if absent:
            covered = self.guard._windows(self.start, time.monotonic_ns(), covering=True)
            for r in rows:
                self.row = r
                if r.role == 'picker_client':
                    for pid, (ticks, _) in self.proven[r].items():
                        need(pid == os.getpid() or (pid in covered and self.guard.workers.get(pid) == ticks),
                             'no continuous worker window during socket attribution')
        if self.batch and 'grant_deferrals' in self.batch:
            for r in rows:
                if r.role != 'picker_client':
                    continue
                self.row = r
                owners = self.proven[r]
                if set(owners) == {os.getpid()}:
                    continue
                need(len(owners) == 1 and self._ipv4_leg(r), 'ambiguous worker client leg')
                pid, = owners
                if self.guard.observe_leg(self.batch, r, pid, self.start, time.monotonic_ns()):
                    self.worker_matches += 1
                else:
                    self.worker_fd_only += 1
        listeners = {r.port for r in rows if r.state == 'LISTEN'}
        for port in ((8090,) if self.router_only or self.moving else (8090, 8080)):
            self.row, self.port = None, port
            need(port in listeners, 'required service listener missing')
        conns = []
        routed = {pid for r in rows if r.role == 'picker_accepted' for pid in self.proven[r]}
        for r in rows:
            self.row = r
            if r.role == 'backend_client' and (not self.moving or not r.owners):
                need(set(self.proven[r]) <= routed | {os.getpid()}, 'router upstream lacks an owned picker leg')
            if r.role.endswith('_accepted'):
                client = self.peers[r.key[::-1]]
                conns.append(dict(port=r.port, peer_port=r.peer[1], client_pids=sorted(self.proven[client]),
                                  server_pids=sorted(self.proven[r])))
        stale = set(self.accept_pending)
        if self.accept_receiver is not None and self.guard.loaded_accept:
            # Only measured router upstreams. Coordinator probes have no
            # authenticated two-leg route and are never positive evidence.
            for up in self.peers.values():
                if up.role != 'backend_client' or len(up.owners) != 1 or not self._literal_leg(up):
                    continue
                pid, fd = up.owners[0]
                if pid != self.guard.router_source[0]:
                    continue
                server = self.peers[up.key[::-1]]
                if server in stale or len(server.owners) != 1 or server.owners[0][0] != self.accept_receiver.source[0]:
                    continue
                leg = (up.local[1], up.peer[1], fd, up.inode, up.cookie)
                route = self.pending.get(up) or self.receiver.peek(pid, self.guard.router['invocation'],
                                                                   self.primary['invocation'], leg)
                accepted = self.accept_receiver.peek((server.local[1], server.peer[1], server.owners[0][1],
                                                      server.inode, server.cookie))
                if route is None or route.purpose != 'dispatch' or accepted is None or server.cookie in self.batch['live_cookies']:
                    continue
                need(self.batch['start_ns'] <= route.at_ns <= route.received_ns <= self.start and
                     self.batch['start_ns'] <= accepted.at_ns <= accepted.received_ns <= self.start,
                     'live accept or router receipt outside measurement sample')
                self.batch['live_cookies'].add(server.cookie)
                self.pending[up] = route
                self.accept_pending[server] = accepted
        for server in self.accept_pending:
            self.row = server
            up = self.peers[server.key[::-1]]
            pid, ticks, group = self.guard.router_source
            need(self.receiver is not None and self._literal_leg(up) and up.role == 'backend_client' and
                 up.evidence == 'reported' and len(up.owners) == 1 and up.owners[0][0] == pid and
                 self.proven[up] == {pid: (ticks, group)}, 'backend accept lacks exact router upstream')
            if up not in self.pending:
                leg = (up.local[1], up.peer[1], up.owners[0][1], up.inode, up.cookie)
                route = self.receiver.take(pid, self.guard.router['invocation'], self.primary['invocation'], leg)
                need(route is not None, 'backend accept lacks matching authenticated route')
                need(self.batch['start_ns'] <= route.at_ns <= route.received_ns <= self.start,
                     'router receipt outside measurement sample')
                self.pending[up] = route
        proofs = [(r, self._verify_route(r, proof, self.accept_pending.get(self.peers[r.key[::-1]])))
                  for r, proof in self.pending.items()]
        for r, fields in proofs:
            self.row = r
            self.receiver.matched += 1
            self.guard._event('router_evidence_matched', matched=self.receiver.matched, **self.evidence(), **fields)
            server = self.peers[r.key[::-1]]
            accept = self.accept_pending.get(server)
            if accept is not None:
                self.row = server
                self.accept_receiver.matched += 1
                data = dict(matched=self.accept_receiver.matched, evidence_kind='stale_fd' if server in stale else 'live_fd',
                            backend_pid=self.accept_receiver.source[0], backend_start_ticks=self.accept_receiver.source[1],
                            backend_group=self.accept_receiver.source[2], netns=self.accept_receiver.netns,
                            leg=accept.leg, accept_at_ns=accept.at_ns, accept_received_ns=accept.received_ns,
                            **self.evidence(), **fields)
                self.guard._event('backend_accept_matched', **data)
                if self.guard.loaded_accept:
                    self.batch['accept_joins'].append(data)
        for r in absent:
            self.row = r
            self.guard._event('socket_attribution_recovered', **self.evidence())
        return bound[ROUTER] if self.router_only else conns

    def run(self):
        try:
            return self.observe()
        except Exception as exc:
            # Never persist raw ss output, command arguments, paths or endpoints.
            reason = str(exc) if isinstance(exc, GuardError) else 'unavailable socket evidence: '+type(exc).__name__
            self.guard._event('socket_attribution_failure', **self.evidence(), reason=reason)
            if self.destroy is not None and self.row is not None and self.row.role == 'backend_accepted':
                self.batch['destroy_failed_row'] = self.row
                try:
                    fields = destroy_diagnostic(self.batch, self.row)
                    fields['reverse_closing_states_in_dump'] = closing_reverse_states(self.captured[0], self.row) if self.captured else []
                except (OSError, ValueError) as diagnostic_error:
                    fields = {'diagnostic_unavailable': type(diagnostic_error).__name__}
                self.guard._event('backend_close_diagnostic', **fields, census_start_ns=self.start, cookie=self.row.cookie)
            raise GuardError(reason) from None


def group_use(name):
    p = cgpath(name)
    ident = p.stat().st_ino
    events = nums(p/'memory.events')
    # CPU accounting is available even when the parent did not delegate the
    # quota controller. Record every applicable quota, including ancestors.
    quotas = {str(node.relative_to(CG)): (node/'cpu.max').read_text().strip()
              for node in (p, *p.parents) if node.is_relative_to(CG) and (node/'cpu.max').is_file()}
    row = dict(group=name, inode=ident, usage_usec=nums(p/'cpu.stat')['usage_usec'],
               memory_bytes=int((p/'memory.current').read_text()), swap_bytes=int((p/'memory.swap.current').read_text()),
               oom=events['oom'], oom_kill=events['oom_kill'], memory_max=(p/'memory.max').read_text().strip(),
               swap_max=(p/'memory.swap.max').read_text().strip(), cpu_quotas=quotas)
    need(p.stat().st_ino == ident, 'cgroup generation changed during sample')
    return row


class Campaign:
    def __init__(self, root: Path, *, initial_preset=SC, allow_switch=True, qualification=False, loaded_accept=False):
        need(initial_preset in (IQ, SC) and (allow_switch or initial_preset == IQ), 'invalid admission mode')
        need(not loaded_accept or qualification, 'loaded candidate requires qualification')
        self.loaded_accept = loaded_accept
        self.candidate = self.candidate_terminal = self.campaign_token = self.private_key = None
        self.revision_check = loaded_accept
        self.stock_argv = None
        self.host_counters_start = self.host_counters_end = None
        self.campaign_switch_active = False
        self.entry_native_total = None
        if loaded_accept:
            from coding_cpu_loaded import authority
            self.authority = authority()
        need(not qualification or (initial_preset == IQ and allow_switch), 'invalid qualification mode')
        self.qualification = qualification
        self.instrumented = qualification or not allow_switch
        self.grant_fence = threading.Lock() if self.instrumented else None
        self.expected_entry = self.transition_policy = None
        if qualification:
            from coding_cpu_transition import QualificationTransitions
            self.transition_policy = QualificationTransitions(loaded_accept=loaded_accept)
        self.initial_preset = initial_preset
        self.allow_switch = allow_switch
        self.entry_terminal = None
        self.root = Path(root)
        self.key = None
        self._helper = self.owner = self.stream = None
        self.router_evidence = self.router_source = None
        self.owned_helpers = {}
        self.router = self.engine = self.selected = self.boot = self.original = None
        self.terminals = self.terminal = self.batch = self.transition = None
        self.admitted = self.leased = self.warming = False
        self.first_error = None
        self.stop = threading.Event()
        self.mu = threading.RLock()
        self.batch_io = threading.Lock()
        self.http_lock = threading.RLock()
        self.workers = {}
        self.threads = []
        self.cpu_prev = {}
        self.harness_ticks = {}
        self.harness_group = self.harness_group_prev = None
        self.host_previous = self.paging = self.host_last = None

    def _event(self, kind, **fields):
        with self.mu:
            if self.stream:
                self.stream.write(json.dumps(dict(event=kind, at_ns=time.monotonic_ns(), **fields),
                                             separators=(',', ':'), allow_nan=False)+'\n')
                self.stream.flush()

    def _fail(self, exc):
        msg = str(exc) if isinstance(exc, GuardError) else 'missing/inconsistent evidence: '+type(exc).__name__
        with self.mu:
            if self.first_error is None:
                self.first_error = msg
                self._event('first_failure', reason=msg)

    def check(self):
        if self.first_error:
            raise GuardError(self.first_error)
        if self.threads:
            need(self.host_last and 0 <= time.monotonic_ns()-self.host_last < 5*NS and
                 all(t.is_alive() for t in self.threads), 'host/slot observer stopped or stale')

    def iq_generation(self, primary):
        if self.loaded_accept:
            return self.selected == ACCEPT and primary == self.candidate and self.terminal == self.candidate_terminal
        return self.selected == self.initial_preset == IQ and primary == self.original['engine']

    def _logs(self, preset):
        if preset == ACCEPT:
            work = self.authority.work(self.engine['invocation'])
            return [LogSpan(work/name, directory=work) for name in ('engine.log', 'server.log')]
        return [LogSpan(p) for p in logpaths(preset)]

    def _http(self, port, path, body=None, *, status=200, deadline=None):
        # Literal IPv4, no proxy, redirect or retry. A total deadline also bounds slow reads.
        need(port in (8080, 8090), 'non-loopback control target')
        need(self.allow_switch or path != '/switch-preset', 'fixed-preset campaign cannot switch')
        until = deadline if deadline is not None else time.monotonic()+5
        left = lambda: max(.001, until-time.monotonic())
        with self.http_lock:
            need(time.monotonic() < until, 'control request deadline expired')
            c = http.client.HTTPConnection('127.0.0.1', port, timeout=left())
            try:
                c.connect()
                sock = c.sock
                if port == 8080 and self.batch is not None and 'source_cookies' in self.batch:
                    from coding_cpu_grant import socket_leg
                    local, peer, _, _, cookie = socket_leg(sock, port)
                    self.batch['source_cookies'].append(((local, peer, cookie), 'coordinator'))
                key = self.private_key if port == 8080 and self.selected == ACCEPT else self.key
                headers = {'Authorization': 'Bearer '+key, 'Connection': 'close'}
                if port == 8090 and self.campaign_token is not None:
                    headers['X-IQ3-Campaign'] = self.campaign_token
                data = None if body is None else json.dumps(body).encode()
                if data is not None:
                    headers['Content-Type'] = 'application/json'
                c.request('GET' if data is None else 'POST', path, data, headers)
                sock.settimeout(left())
                with c.getresponse() as r:
                    need(r.status == status, f'{path} HTTP {r.status} (expected {status})')
                    raw = bytearray()
                    # A length-delimited response closes the underlying socket on
                    # the last read. Do not set another timeout on its closed FD.
                    while not r.isclosed():
                        need(time.monotonic() < until, f'{path} response exceeded deadline')
                        sock.settimeout(left())
                        block = r.read1(65536)
                        if not block:
                            break
                        raw.extend(block)
                        need(len(raw) <= 16 << 20, 'oversized control response')
                    return json.loads(raw)
            finally:
                c.close()

    def _status(self):
        s = self._http(8090, '/status')
        need(isinstance(s, dict) and type(s.get('busy')) is bool and 'switch_error' in s
             and 'preset' in s, 'incomplete picker status')
        return {k: s.get(k) for k in ('engine', 'preset', 'busy', 'switch_error', 'selected_engine',
                                      'selected_strata_preset', 'strata_preset', 'n_ctx', 'slots')}

    def _stable(self, preset):
        need(not os.path.lexists(CFG/'sglang-quality-campaign.json'), 'existing/dangling stock campaign pointer')
        info = units(*UNITS)
        router = binding(info[ROUTER])
        primary = binding(info[engine_unit(preset)])
        need(router == self.router and all(v['ActiveState'] == 'inactive' and not v['ControlGroup']
             for n, v in info.items() if n not in (ROUTER, primary['unit'])), 'unrelated active engine or router drift')
        self._connections(primary, idle=True)
        st = self._status()
        pair = {SC:('sglang',''), IQ:('strata',IQ_NAME), ACCEPT:('local',ACCEPT)}[preset]
        fields = dict(s.split('=', 1) for s in (APP/'.engine-state').read_text().splitlines() if '=' in s)
        need(not st['busy'] and not st['switch_error'] and st['preset'] == preset and
             (st['engine'], st['strata_preset'] or '') == pair and
             (st['selected_engine'], st['selected_strata_preset'] or '') == pair and
             (fields['ENGINE'], fields['STRATA_PRESET']) == pair and st['n_ctx'] == 131072,
             'picker, deployed engine state and active unit disagree or are busy')
        return primary, st

    def _metadata(self, preset):
        model = MODELS[preset]
        entries = self._http(8080, '/v1/models')['data']
        matches = [m for m in entries if m.get('id') == model]
        need(len(matches) == 1, 'selected model missing or ambiguous in authenticated /v1/models')
        if preset == SC:
            need(len(entries) == 1 and matches[0]['max_model_len'] == 131072, 'SC4 logical context mismatch')
            gate = load(SEALED/'acceptance/startup_flags.json')
            keys = ('chunked_prefill_size', 'context_length', 'max_prefill_tokens', 'max_running_requests',
                    'max_total_num_tokens', 'max_total_tokens', 'mem_fraction_static', 'served_model_name',
                    'speculative_eagle_topk', 'speculative_num_draft_tokens', 'speculative_num_steps')
            expected = gate['effective']
            need(gate['passed'] is True and set(expected) == set(keys) and expected['context_length'] == 131072
                 and expected['max_running_requests'] == 1 and expected['served_model_name'] == model
                 and gate['config']['sha256'] == sha(SC_CFG) and gate['launcher']['sha256'] ==
                 sha(APP/'scripts/quality-sglang-launch-v1.py'), 'accepted SC4 recipe/launcher differs')
            info = self._http(8080, '/server_info')
            need(all(info.get(k) == expected[k] for k in keys), 'effective SC4 scheduler/recipe differs')
            result = {'effective': {k: info[k] for k in keys}, 'recipe_sha256': gate['config']['sha256']}
        else:
            path = self.authority.work(self.engine['invocation'])/'launch.json' if preset == ACCEPT else IQ_CFG
            cfg = load(path)
            recipe = load(IQ_PRESET)
            approved = {'schema': 'strata.launch/1', 'name': IQ_NAME, 'family': 'qwen', 'model': 'IQ3_XXS',
                        'model_path': None, 'data_dir': str(BASE.parent), 'context': 131072, 'parallel': 3,
                        'kv': 'int8', 'vision': 'gpu', 'access': 'lan', 'port': 8080, 'tune': 'skip',
                        'tuned_preset': None, 'gpus': None, 'extra': {'--mmap-experts': 'off',
                        '--resident-experts': 'on', '--vram-reserve-mib': '1280'}}
            need(all(recipe.get(k) == v for k, v in approved.items()) and recipe['api_key'] == self.key and
                 cfg['api_key'] == (self.private_key if preset == ACCEPT else self.key) and
                 cfg.get('model_name') == model and cfg.get('port') == 8080 and
                 not cfg.get('reasoning_close_retry') and not cfg.get('reasoning_loop_recovery'),
                 'unexpected IQ3 recipe, credential or recovery settings')
            h = self._http(8080, '/health')
            need(h.get('status') == 'ok' and h.get('loaded') is True and h.get('model') == model and
                 h.get('max_context') == 131072 and matches[0]['meta']['n_ctx'] == 131072,
                 'IQ3 readiness or logical context mismatch')
            result = {'effective': approved, 'generated_config_sha256': sha(path)}
            if self.revision_check:
                from coding_cpu_loaded import process_revision
                result['revision'] = process_revision(preset, self.engine, self.terminal, cfg)
                actual = result['revision']['native']['argv_sha256']
                if self.stock_argv is None:
                    need(preset == IQ, 'missing admitted stock effective argv')
                    self.stock_argv = actual
                need(actual == self.stock_argv, 'native effective arguments differ from stock admission')
        slots = self._idle(preset)
        if self.revision_check and preset != SC:
            result['slots'] = slots
        return result

    def _idle(self, preset):
        if preset == SC:
            need(self._load() == 0, 'SC4 has queued/active work')
        else:
            slots = clean_slots(self._http(8080, '/slots'))
            work = self._http(8080, '/v1/telemetry')['work']
            need(all(not s['is_processing'] for s in slots) and work.get('admission_reserved') == 0 and
                 work.get('requests') == [], 'IQ3 has queued/active work')
            return slots

    def _load(self):
        rows = self._http(8080, '/get_load')
        need(isinstance(rows, list) and rows and all(type(r.get(k)) is int and r[k] >= 0 for r in rows
             for k in ('num_reqs', 'num_waiting_reqs')), 'missing SGLang scheduler load')
        return sum(r['num_reqs'] + r['num_waiting_reqs'] for r in rows)

    def _native_count(self):
        m = self._http(8080, '/metrics?requests=all')
        n = m['totals']['requests']
        need(m['engine']['model'] == MODELS[IQ] and type(n) is int and n >= 0, 'native request counter missing')
        return n

    def _windows(self, start, end, *, covering=False):
        with self.mu:
            if self.batch is None:
                return set()
            return {w['pid'] for w in self.batch['windows'] if
                    (w['open_ns'] <= (start if covering else end) and
                     (w['close_ns'] is None or w['close_ns'] >= (end if covering else start)))}

    def _connections(self, primary, idle=False):
        with self.http_lock:
            b = self.batch
            if not self.instrumented or idle or b is None:
                return _SocketSample(self, primary, idle, router_only=False).run()
            with self.grant_fence:
                t0 = time.monotonic_ns()
                sample = _SocketSample(self, primary, idle, router_only=False)
                failed = False
                try:
                    return sample.run()
                except Exception as exc:
                    failed = True
                    self._fail(exc)  # publish failure before releasing pending grants
                    raise
                finally:
                    t1 = time.monotonic_ns()
                    last = b.get('last_census_end_ns')
                    self._event('grant_epoch_census', start_ns=t0, end_ns=t1, duration_ns=t1-t0,
                                gap_ns=None if last is None else t0-last, failed=failed,
                                worker_matches=sample.worker_matches, worker_fd_only=sample.worker_fd_only)
                    b['last_census_end_ns'] = t1

    def _router_listener(self):
        # Authenticate only the picker listener before presenting its credential;
        # the subsequent quiet admission separately inventories both ports and all clients.
        with self.http_lock:
            return _SocketSample(self, None, idle=True, router_only=True).run()

    @property
    def helper(self):
        return self._helper

    @helper.setter
    def helper(self, value):
        if value is not None:
            need(value.invocation and value.group.endswith('/'+value.unit), 'cannot bind helper generation')
            self.owned_helpers[value.unit] = value.group, value.invocation
        self._helper = value

    def _warm(self, preset, deadline):
        self.check()
        start = time.monotonic()
        self.warming = True
        try:
            before = self._native_count() if preset != SC else 0
            logs = self._logs(preset)
            data = self._http(8090, '/v1/chat/completions', {
                'model': preset, 'messages': [{'role': 'user', 'content': 'What is 3+4? Return only the integer.'}],
                'temperature': 0, 'stream': False, 'max_tokens': 32, 'chat_template_kwargs': {'enable_thinking': False}},
                deadline=min(deadline, start+120))
            choice, = data['choices']
            need(data['model'] == MODELS[preset] and choice['finish_reason'] == 'stop' and
                 choice['message']['content'].strip() == '7' and not choice['message'].get('tool_calls'),
                 'incorrect picker warm answer, stop or model identity')
            need(time.monotonic() <= deadline, 'selection-to-answer deadline exceeded')
            answered = time.monotonic()
            if preset == SC:
                # HTTP completion can precede retirement from SGLang's running batch.
                # Only the one proven warmup may drain; pre-admission idle stays strict.
                until = min(deadline, answered + 5)
                while (load := self._load()) != 0:
                    self.check()
                    self._connections(self.engine, idle=True)
                    need(load == 1 and time.monotonic() < until, 'SC4 did not drain its single warmup')
                    time.sleep(.05)
            else:
                self._idle(preset)
            spans = [span.read() for span in logs]
            actual = self._native_count()-before if preset != SC else sum(s['posts'] for s in spans)
            if self.loaded_accept and preset == IQ and not self.admitted and actual == 1:
                self.entry_native_total = before + actual
            need(actual == 1, 'warmup was not the unique inference in its service window')
            return {'model': data['model'], 'answer': '7', 'finish_reason': 'stop',
                    'start': start, 'end': answered, 'drained': time.monotonic(), 'log_windows': spans, 'dispatches': actual}
        finally:
            self.warming = False

    def _gpu_owners_allowed(self, current, groups, expected, transition):
        allowed = [u['ControlGroup'] for k, u in current.items() if k == expected or
                   (self.allow_switch and transition and k in transition)]
        return all(any(inside(group, parent) for parent in allowed) for group in groups)

    def _host(self):
        start = time.monotonic_ns()
        v = nums(Path('/proc/vmstat'))
        row = {k: v[k] for k in ('pswpin', 'pswpout', 'oom_kill')}
        if self.loaded_accept:
            self.host_counters_end = row.copy()
            if self.host_counters_start is None:
                self.host_counters_start = self.host_counters_end
        row.update(start_ns=start, boot=BOOT.read_text().strip())
        mem = Path('/proc/meminfo').read_text()
        row['mem_available_bytes'] = int(re.search(r'^MemAvailable:\s+(\d+) kB$', mem, re.M)[1])*1024
        ticks = [int(v) for v in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
        need(len(ticks) == 8, 'host CPU counters unavailable')
        total, busy = sum(ticks), sum(ticks)-ticks[3]-ticks[4]
        prev = self.host_previous
        row['cpu_busy_fraction'] = None if prev is None else (busy-prev[1])/max(1, total-prev[0])
        self.host_previous = total, busy
        q = cmd('nvidia-smi', '--id=0', '--query-gpu=utilization.gpu,memory.free,memory.used',
                '--format=csv,noheader,nounits')
        row['gpu_utilization_pct'], row['gpu_free_mib'], row['gpu_used_mib'] = map(int, q.strip().split(','))
        gpus = [int(s) for s in cmd('nvidia-smi', '--id=0', '--query-compute-apps=pid',
                                   '--format=csv,noheader,nounits').splitlines()]
        primary, selected, transition = self.engine, self.selected, self.transition
        presets = (SC, IQ, ACCEPT) if self.loaded_accept else (SC, IQ)
        info = units(*(engine_unit(p) for p in presets), ROUTER)
        if self.router is not None:
            need(binding(info[ROUTER]) == self.router, 'router generation changed')
        current = {}
        for preset in presets:
            u = info[engine_unit(preset)]
            if u['ControlGroup'] and u['ActiveState'] in ('activating', 'active', 'deactivating'):
                current[preset] = u
        # A legitimate picker transition is the only time either primary generation
        # may disappear. The sealed switch observer independently proves old release.
        if transition is None and primary:
            need(set(current) == {selected} and binding(current[selected]) == primary and gpus,
                 'engine generation or GPU ownership lost')
        expected = selected if primary else self.initial_preset
        gpu_groups = {pid: pidgroup(pid) for pid in gpus}
        row.update(gpu_pids=gpu_groups, generation={k: v['InvocationID'] for k, v in current.items()},
                   transition=transition)
        problems = []
        if not self._gpu_owners_allowed(current, gpu_groups.values(), expected, transition):
            problems.append('unexpected GPU compute process')
        groups = {}
        for k, u in current.items():
            group = u['ControlGroup']
            try:
                groups['engine:'+k] = group_use(group)
            except FileNotFoundError:
                if not transition:
                    raise
        helper = self.helper
        if helper is not None:
            try:
                h = units(helper.unit)[helper.unit]
                b = binding(h)
                need((b['group'], b['invocation']) == (helper.group, helper.invocation), 'helper generation changed')
                groups['helper'] = group_use(b['group'])
            except (GuardError, FileNotFoundError):
                # Owner clears the handle before its verified stop; do not
                # attribute a disappearing post-batch group to a new batch.
                if self.helper is helper:
                    raise
        # The systemd-run client is a harness subprocess, not the process running
        # the check. Its cgroup's CPU usage is NOT a measure of sandbox execution.
        for p in self.check_parent.glob(self.check_prefix+'*.service'):
            if re.fullmatch(re.escape(self.check_prefix)+r'[0-9a-f]{32}\.service', p.name):
                try:
                    groups['check:'+p.name] = group_use('/'+str(p.relative_to(CG)))
                except FileNotFoundError:
                    continue  # journal accounting below, not a zero-CPU sample
        # No double-counting: report independent service groups and harness PID
        # CPU. Do not charge the enclosing app/session slice to the experiment.
        groupnames = sorted(v['group'] for v in groups.values())
        need(not any(inside(b, a) for i, a in enumerate(groupnames) for b in groupnames[i+1:]),
             'overlapping CPU attribution cgroups')
        for role, g in groups.items():
            token = g['group'], g['inode']
            last = self.cpu_prev.get(token)
            g['cpu_seconds_delta'] = None if last is None else (g['usage_usec']-last)/1_000_000
            need(last is None or g['usage_usec'] >= last, 'cgroup CPU counter reset')
            self.cpu_prev[token] = g['usage_usec']
            if (role == 'helper' or role.startswith('check:')) and (
                    g['oom'] or g['oom_kill'] or g['swap_bytes'] or g['swap_max'] != '0'):
                problems.append('helper/check OOM or swap isolation violation')
        row['groups'] = groups
        with self.mu:
            registered = dict(self.workers)
        registered[os.getpid()] = self.self_start
        harness = {}
        for pid, generation in registered.items():
            try:
                got, tick = procstat(pid)
            except FileNotFoundError:
                continue
            if got != generation:
                continue
            k = pid, got
            harness[pid] = (tick-self.harness_ticks.get(k, tick))/os.sysconf('SC_CLK_TCK')
            self.harness_ticks[k] = tick
        row['harness_pid_cpu_seconds_delta'] = harness
        row['harness_cpu_scope'] = 'coordinator and live registered workers only; service cgroups separate'
        enclosing = group_use(self.harness_group)
        local_pids = {int(v) for v in (cgpath(self.harness_group)/'cgroup.procs').read_text().split()}
        nested = any(cgpath(self.harness_group).glob('*/cgroup.procs'))
        exclusive = not nested and local_pids <= registered.keys()
        prev_usec = self.harness_group_prev
        row['harness_cgroup'] = {'group': self.harness_group, 'inode': enclosing['inode'],
                                 'exclusive_to_registered_processes': exclusive,
                                 'usage_usec': enclosing['usage_usec'], 'cpu_seconds_delta': None if prev_usec is None
                                 else (enclosing['usage_usec']-prev_usec)/1_000_000}
        # Excludes systemd sandbox units. An inclusive shared terminal/session
        # counter is diagnostic only; never add it to the PID or service totals.
        self.harness_group_prev = enclosing['usage_usec']
        row['end_ns'] = time.monotonic_ns()
        if self.paging is None:
            self.paging = Paging(os.sysconf('SC_PAGE_SIZE'), row)
        else:
            row['paging'] = self.paging.observe(row)
            problems.extend(row['paging']['violations'])
        self.host_last = row['end_ns']
        if row['mem_available_bytes'] < 8 << 30:
            problems.append('MemAvailable below 8 GiB')
        if primary and not transition and row['gpu_free_mib'] < 512:
            problems.append('warm GPU free memory below 512 MiB')
        self._event('host_sample', **row, violations=problems)
        with self.mu:
            b = self.batch
            if b and b['start_ns'] <= start:
                r = b['resources']
                r['samples'] += 1
                if self.loaded_accept:
                    counters = {k:row[k] for k in ('pswpin','pswpout','oom_kill')}
                    baseline = r.setdefault('kernel_counters_start',counters)
                    r['kernel_counter_deltas'] = {k:v-baseline[k] for k,v in counters.items()}
                r['min_mem_available_bytes'] = min(r.get('min_mem_available_bytes', row['mem_available_bytes']),
                                                   row['mem_available_bytes'])
                r['min_gpu_free_mib'] = min(r.get('min_gpu_free_mib', row['gpu_free_mib']), row['gpu_free_mib'])
                r['peak_gpu_utilization_pct'] = max(r.get('peak_gpu_utilization_pct', 0), row['gpu_utilization_pct'])
                for role, g in groups.items():
                    if g['cpu_seconds_delta'] is not None:
                        totals = r['sampled_cpu_seconds']
                        key = role.split(':', 1)[0]
                        totals[key] = totals.get(key, 0) + g['cpu_seconds_delta']
                r['sampled_cpu_seconds']['harness_processes'] += sum(harness.values())
                r['peak_rolling_paging_bytes'] = max(r.get('peak_rolling_paging_bytes', 0),
                                                     row.get('paging', {}).get('rolling_bytes', 0))
        need(not problems, '; '.join(problems))

    def _sample_batch(self, fast):
        with self.batch_io:
            if self.first_error:
                return  # keep the last native count and first failed socket sample
            b = self.batch
            if b is None:
                if not fast and self.admitted and self.router and self.engine and not self.first_error:
                    # Includes inter-arm idle, helper startup/shutdown and explicit
                    # switches (only their actual unit cgroups may do readiness work).
                    with self.http_lock:
                        peers = self._connections(self.engine)
                    self._event('unscored_connections', peers=peers, transition=self.transition)
                return
            if fast:
                if not self._samples_slots(b['arm']):
                    return
                t0 = time.monotonic_ns()
                slots = clean_slots(self._http(8080, '/slots'))
                t1 = time.monotonic_ns()
                active = [s['id'] for s in slots if s['is_processing']]
                owned = self._windows(t0, t1, covering=True)
                touching = self._windows(t0, t1)
                need(len(active) <= len(touching), 'processing slots outside run-owned windows')
                # Do not call a grant overlap proof when any counted processing
                # slot could have belonged to a window that opened/closed mid-read.
                proven = len(active) if owned == touching and len(owned) >= len(active) else 0
                if self.instrumented and proven:
                    b['slot_candidates'].append(dict(start_ns=t0, end_ns=t1, processing_ids=active,
                                                      covering_worker_pids=sorted(owned)))
                elif proven > b['max_processing_slots']:
                    b['max_processing_slots'] = proven
                    b['slot_proof'] = {'start_ns': t0, 'end_ns': t1, 'processing_ids': active,
                                       'covering_worker_pids': sorted(owned)}
                self._event('slots', start_ns=t0, end_ns=t1, slots=slots, covering_pids=sorted(owned))
                last = b['last_slot_start']
                need(last is None or t0-last < NS, 'lost 200 ms slot observer')
                b['last_slot_start'] = t0
                b['slot_samples'] += 1
                return
            conns = self._connections(self.engine)
            t0 = time.monotonic_ns()
            if self.selected == SC:
                work = self._load()
            else:
                work = sum(s['is_processing'] for s in clean_slots(self._http(8080, '/slots')))
            t1 = time.monotonic_ns()
            need(work <= len(self._windows(t0, t1)), 'scheduler load exceeds owned request windows')
            logs = [w.read() for w in b['logs']]
            n = self._batch_count(b, logs)
            with self.mu:
                granted = len(b['windows'])
            need(b['last_count'] <= n <= granted, 'unaccounted backend requests or counter reset')
            b.update(last_count=n, observed_load_samples=b['observed_load_samples']+1)
            self._event('ownership', arm=b['arm'], load=work, completed_or_dispatched=n,
                        granted=granted, connections=conns, generation=self.engine['invocation'])

    def _samples_slots(self, arm):
        return arm == 'D' or (self.instrumented and arm == 'C')

    def _batch_count(self, b, logs):
        if self.selected == SC:
            return sum(w['posts'] for w in logs)
        b['last_native_total'] = self._native_count()
        return b['last_native_total'] - b['base_count']

    def _loop(self, callback, interval):
        due = time.monotonic()
        while not self.stop.wait(max(0, due-time.monotonic())):
            try:
                callback()
            except Exception as exc:
                self._fail(exc)
            due += interval
            if due < time.monotonic():
                due = time.monotonic()

    def _freeze(self):
        config_paths = [SC_CFG, IQ_PRESET, APP/'scripts/quality-runtime.py', APP/'scripts/context-router.py',
                        APP/'scripts/switch-engine.sh', SEALED/'acceptance/startup_flags.json']
        if not self.allow_switch:
            config_paths = [IQ_PRESET, IQ_CFG, APP/'scripts/context-router.py']
        return {'python': platform.python_version(), 'kernel': platform.release(),
                'systemd': cmd('systemctl', '--version').splitlines()[0],
                'gpu': cmd('nvidia-smi', '--id=0', '--query-gpu=name,uuid,driver_version,memory.total',
                           '--format=csv,noheader,nounits').strip(),
                'cpu_topology': json.loads(cmd('lscpu', '--json', '--extended=CPU,CORE,SOCKET,NODE,ONLINE')),
                'allowed_cpus': sorted(os.sched_getaffinity(0)), 'harness_group': group_use(pidgroup(os.getpid())),
                'recipe_sha256': {str(p): sha(p) for p in config_paths}}

    def admit(self):
        need(self.owner is None and self.stream is None, 'admission may not be retried')
        self.stream = (self.root/'guard.jsonl').open('x', encoding='utf-8')
        os.chmod(self.root/'guard.jsonl', 0o600)
        try:
            # An abstract AF_UNIX address is a run-lifetime singleton independent
            # of (and never substituted for) the two picker/campaign file leases.
            self.owner = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.owner.bind('\0strata-coding-cpu-coordinator-'+str(os.getuid()))
            if self.instrumented and self.expected_entry is None:
                self.router_evidence = RouterEvidence()
            self.self_start = procstat(os.getpid())[0]
            self.harness_group = pidgroup(os.getpid())
            tag = os.environ.get('QUALITY_CAMPAIGN_ID', '')
            need(re.fullmatch(r'[A-Za-z0-9]{1,40}', tag), 'missing or invalid run-unique sandbox prefix')
            self.check_prefix = 'quality-'+tag+'-check-'
            self.check_parent = cgpath('/user.slice/user-%d.slice/user@%d.service/app.slice' %
                                       (os.getuid(), os.getuid()))
            need(self.check_parent.is_dir(), 'cannot observe transient sandbox cgroups')
            self.boot = BOOT.read_text().strip()
            self._host()
            for label, fn, interval in (('host', self._host, 1), ('clients', lambda: self._sample_batch(False), 1),
                                        ('slots', lambda: self._sample_batch(True), .2)):
                t = threading.Thread(target=self._loop, args=(fn, interval), name='coding-cpu-'+label, daemon=True)
                t.start()
                self.threads.append(t)
            preset = self.initial_preset
            self.key = load(SC_CFG if preset == SC else IQ_PRESET)['api_key']
            need(isinstance(self.key, str) and self.key and '\r' not in self.key and '\n' not in self.key,
                 'missing/invalid production credential')
            if preset == IQ:
                need(self.key == load(IQ_CFG)['api_key'], 'IQ3 generated credential differs from recipe')
            self.router = self._router_listener()
            if self.router_evidence is not None:
                self.router_source = _router_source(units(ROUTER)[ROUTER], self.router)
            status = self._status()
            self._event('initial_picker', **{k: v for k, v in status.items() if k != 'switch_error'},
                        switch_error_present=bool(status['switch_error']))
            need(status['preset'] == preset and status['busy'] is False and not status['switch_error'],
                 f'deferred: picker is not idle on {preset}')
            # A foreign stream may already hold the router's shared lease. Check
            # peers first so this is reported as a deferral, not lock contention.
            unit = preset+'.service'
            self._connections(binding(units(unit)[unit]), idle=True)
            with locks(shared_switch=False):
                self.engine, st = self._stable(preset)
                self.selected = preset
                self.original = {'preset': preset, 'boot': self.boot, 'boot_config': boot_config(),
                                 'router': dict(self.router), 'engine': dict(self.engine)}
                self.terminals = inventory_terminals()
                self.terminal = receipt(preset, self.engine['invocation'], self.boot, self.terminals)
                self.entry_terminal = dict(self.terminal)
                if self.expected_entry is not None:
                    from coding_cpu_transition import require_entry
                    require_entry(self.expected_entry, self.original, self.entry_terminal)
                meta = self._metadata(preset)
                self._event('admission_snapshot', original=self.original, metadata=meta,
                            terminals=self.terminals, environment=self._freeze())
            # The router itself needs a shared switch lease for chat.
            with locks():
                need(self._stable(preset)[0] == self.engine, 'generation drift at admission')
                self.check()
                self._confirm_free_gpu()
                warm = self._warm(preset, time.monotonic()+120)
            self.check()
            self.admitted = True
            initial = dict(verified=True, original=self.original, terminal=self.terminal, warm=warm)
            if self.loaded_accept:
                self.transition_policy.prepared(preset, preset, self.engine, self.terminal)
                initial['revision'] = meta['revision']
            self._event('admitted', **initial)
            return initial
        except BaseException as exc:
            if self.router_evidence is not None:
                self.router_evidence.close()
            self._fail(exc)
            raise

    def _confirm_free_gpu(self):
        val = cmd('nvidia-smi', '--id=0', '--query-gpu=memory.free', '--format=csv,noheader,nounits')
        gpus = [int(s) for s in cmd('nvidia-smi', '--id=0', '--query-compute-apps=pid',
                                   '--format=csv,noheader,nounits').splitlines()]
        need(int(val.strip()) >= 512 and gpus and
             all(inside(pidgroup(pid), self.engine['group']) for pid in gpus), 'warmed GPU headroom/ownership failed')

    def _terminal_inventory(self):
        live = inventory_terminals()
        need(all(live.get(k) == v for k, v in self.terminals.items()), 'retained terminal changed/disappeared')
        return live

    def _checks_empty(self):
        for p in self.check_parent.glob(self.check_prefix+'*.service'):
            try:
                if nums(p/'cgroup.events')['populated']:
                    return False
            except FileNotFoundError:
                if p.exists():
                    raise
        return True

    def _drained(self):
        need(self.batch is None and self.helper is None, 'owned batch/helper not released')
        for pid, ticks in self.workers.items():
            try:
                live, _ = procstat(pid)
            except FileNotFoundError:
                continue
            need(live != ticks, 'owned episode process has not exited')
        need(self._checks_empty(), 'owned sandbox cgroup has not drained')
        if self.owned_helpers:
            # Parent clears .helper before issuing the generation-checked stop.
            # Clearing a Python reference alone is never a release proof.
            need(not cmd('ss', '-Hlnt', '( sport = :18087 )').strip(), 'helper listener still present')
            for unit, (group, _) in self.owned_helpers.items():
                u = units(unit)[unit]
                need(u['ActiveState'] == 'inactive' and not u['ControlGroup'] and
                     (not cgpath(group).exists() or nums(cgpath(group)/'cgroup.events')['populated'] == 0),
                     'helper service/cgroup not released')

    def _boot_unchanged(self):
        observed = boot_config()
        original = self.original['boot_config']
        if self.loaded_accept and self.selected == ACCEPT:
            # A collected unit may not acquire boot links or persist.
            unit = engine_unit(ACCEPT)
            need(observed['enablement'][unit] == 'transient' and self.engine == binding(units(unit)[unit]),
                 'candidate no longer a collected transient generation')
            observed['enablement'][unit] = original['enablement'][unit]
        return observed == original

    def authorize_comparison(self):
        self.check()
        need(self.qualification and self.admitted and not self.leased and self.transition is None and
             (self.iq_generation(self.engine) if self.loaded_accept else
              self.selected == IQ and self.engine == self.original['engine'] and self.terminal == self.entry_terminal),
             'cannot authorize comparison outside the admitted IQ3 generation')
        self._drained()
        self.transition_policy.authorize()

    def prepare(self, preset):
        try:
            return self._prepare(preset)
        except BaseException as exc:
            self._fail(exc)
            raise

    def _prepare(self, preset):
        need(self.admitted and not self.leased and (preset in (IQ,SC) or self.loaded_accept and preset==ACCEPT),
             'cannot select outside idle owned campaign')
        if self.transition_policy is not None:
            self.transition_policy.before_prepare(self.selected, preset)
        if not self.allow_switch:
            need(preset == self.selected == self.initial_preset and self.engine == self.original['engine']
                 and self.terminal == self.entry_terminal and self.transition is None,
                 'fixed preset, entry invocation or terminal changed')
        self._drained()
        self.check()
        start = time.monotonic()
        previous = self.selected
        switch = previous != preset
        incoming_at = start
        with locks(shared_switch=False):
            need(self._stable(previous)[0] == self.engine, 'unexpected outgoing generation')
            self._idle(previous)
            need(self.terminals == self._terminal_inventory(), 'unexpected retained switch since last cell')
            need(self._boot_unchanged(), 'boot policy changed during campaign')
            if self.qualification and switch:
                need(self.key == load(SC_CFG)['api_key'] == load(IQ_CFG)['api_key'] == load(IQ_PRESET)['api_key'],
                     'comparison credentials differ')
            if self.loaded_accept and switch:
                from coding_cpu_loaded import coordinator_alive
                need(coordinator_alive(os.getpid(),self.self_start), 'coordinator identity no longer live')
                self.check()
                if self.campaign_token is None:
                    need(previous == IQ and preset == ACCEPT and self.engine == self.original['engine'],
                         'private selection session requires original stock IQ3')
                    need(self._native_count() == self.entry_native_total, 'unaccounted backend requests on entry stock')
                    self.campaign_token = self.authority.open_session(self.root, self.router, self.engine)
                self.transition = (previous, preset)
                incoming_at = time.monotonic()
                self._event('switch_post', outgoing=previous, target=preset, start=incoming_at, transport='leased_owner')
                self.campaign_switch_active = True
                try:
                    self.authority.switch(preset, previous, self.engine)
                finally:
                    self.campaign_switch_active = False
        # Only legacy modes use the public selector (never under its leases).
        if switch and not self.loaded_accept:
            self.check()
            self.transition = (previous, preset)
            incoming_at = time.monotonic()
            self._event('switch_post', outgoing=previous, target=preset, start=incoming_at)
            self._http(8090, '/switch-preset', {'preset': preset}, status=202, deadline=incoming_at+5)
            until = incoming_at+180
            while time.monotonic() < until:
                self.check()
                st = self._status()
                need(not st['switch_error'], 'picker reported a switch failure')
                if not st['busy'] and st['preset'] == preset:
                    break
                time.sleep(min(1, max(0, until-time.monotonic())))
            else:
                raise GuardError('picker selection timed out')
        else:
            until = incoming_at+180
        with locks():
            primary, status = self._stable(preset)
            t = time.monotonic()
            now = self._terminal_inventory()
            new = now.keys()-self.terminals.keys()
            need((len(new) == 1 if switch else not new), 'missing/unexpected retained terminal after selection')
            term = receipt(preset, primary['invocation'], self.boot, new if switch else now)
            if not self.allow_switch:
                need(primary == self.original['engine'] and term == self.entry_terminal,
                     'live generation or terminal differs from fixed entry snapshot')
            if switch:
                need(primary['invocation'] != self.engine['invocation'] and
                     incoming_at <= term['monotonic'] <= t, 'switch terminal not from this POST')
            else:
                need(self.engine == primary and self.terminal == term, 'same-primary generation is not warm and pinned')
            if self.transition_policy is not None:
                self.transition_policy.prepared(previous, preset, primary, term)
            self.engine, self.selected, self.terminals, self.terminal = primary, preset, now, term
            if self.loaded_accept:
                self.private_key = self.authority.backend_key(primary['invocation']) if preset == ACCEPT else None
                if preset == ACCEPT and self.candidate is None:
                    self.candidate, self.candidate_terminal = primary, term
            self.transition = None
            self._confirm_free_gpu()
            meta = self._metadata(preset)
            self.check()
            warm = self._warm(preset, until)
            need(binding(units(primary['unit'])[primary['unit']]) == primary, 'generation changed during warm answer')
        self.check()
        out = dict(verified=True, preset=preset, switched=switch, same_generation_warm_cache=not switch,
                   generation=primary, terminal=term, status=status, metadata=meta, warm=warm,
                   prepare_start=start, selection_to_idle_s=t-incoming_at, selection_to_answer_s=warm['end']-incoming_at)
        self._event('prepared', **out)
        return out

    @contextmanager
    def lease(self):
        need(self.admitted and not self.leased and self.transition is None, 'invalid measurement lease state')
        self.check()
        with locks():
            try:
                generation, _ = self._stable(self.selected)
                need(generation == self.engine and self.terminals == self._terminal_inventory(),
                     'generation/terminal changed before lease acquisition')
                self._idle(self.selected)
                self._confirm_free_gpu()
                self.leased = True
                self._event('lease_acquired', invocation=generation['invocation'])
            except BaseException as exc:
                self._fail(exc)
                raise
            try:
                yield self
            finally:
                self.leased = False
                self._event('lease_releasing', invocation=generation['invocation'])

    def begin_batch(self, arm):
        self.check()
        need(not self.qualification or (arm in ('B', 'C', 'D') and
             (arm == 'B' or self.iq_generation(self.engine))), 'arm not in matched coding plan')
        need(self.allow_switch or (arm in ('C', 'D') and self.selected == self.initial_preset),
             'fixed IQ3 campaign accepts only C and D')
        need(self.leased and self.batch is None and arm in ('A', 'B', 'C', 'D', 'E', 'F') and
             (self.selected in (IQ, ACCEPT)) == (arm in ('C', 'D')) and (self.helper is not None) == (arm == 'F'),
             'incorrect arm, helper or measurement lease')
        with self.batch_io:
            need(self._stable(self.selected)[0] == self.engine, 'generation drift before measured batch')
            self._idle(self.selected)
            c = cmd('journalctl', '--user', '-b', '-n', '1', '--no-pager', '-o', 'json',
                    '--output-fields=__CURSOR')
            cursor = json.loads(c)['__CURSOR']
            need(isinstance(cursor, str) and cursor, 'missing journal cursor before sandbox checks')
            b = dict(arm=arm, start_ns=time.monotonic_ns(), cursor=cursor,
                     base_count=self._native_count() if self.selected != SC else 0,
                     logs=self._logs(self.selected), open={}, windows=[], last_count=0,
                     observed_load_samples=0, max_processing_slots=0, slot_proof=None, slot_samples=0,
                     resources={'samples': 0, 'sampled_cpu_seconds': {'harness_processes': 0.0}}, last_slot_start=None)
            b['last_native_total'] = b['base_count']
            if self.instrumented:
                b.update(slot_candidates=[], grant_deferrals=[])
            if self.qualification:
                from coding_cpu_destroy import DestroyEvidence
                b['source_cookies'] = deque(maxlen=256)
                try:
                    with ExitStack() as opening:
                        b['destroy_monitor'] = DestroyEvidence()
                        opening.callback(b['destroy_monitor'].close)
                        if (arm in ('C', 'D') and self.admitted and not self.warming and self.transition is None and
                                self.expected_entry is None and self.iq_generation(self.engine) and
                                self.router == self.original['router']):
                            b.update(live_cookies=set(), accept_joins=[], router_loss_start=self.router_evidence.losses)
                            b['accept_monitor'] = BackendAcceptObserver(self.engine)
                            opening.callback(b['accept_monitor'].close)
                        self.batch = b
                        opening.pop_all()
                except BaseException as exc:
                    self._fail(exc)
                    raise
            else:
                self.batch = b
            self._event('batch_open', arm=arm, preset=self.selected, start_ns=b['start_ns'],
                        terminal=self.terminal, invocation=self.engine['invocation'])
        # Guarantee boundary observations even for quick all-failure episodes.
        try:
            self._sample_batch(False)
            self._sample_batch(True)
        except Exception as exc:
            self._fail(exc)
            raise

    def observe_worker(self, pid):
        self.check()
        with self.mu:
            need(self.batch is not None and type(pid) is int and pid > 1 and pid != os.getpid(),
                 'invalid episode worker registration')
            start, cpu = procstat(pid)
            proc = Path(f'/proc/{pid}')
            need(proc.stat().st_uid == os.getuid() and int((proc/'stat').read_bytes().rsplit(b') ', 1)[1].split()[1])
                 == os.getpid(), 'episode PID not an owned child')
            self.workers[pid] = start
            self.harness_ticks[(pid, start)] = cpu
            self._event('worker', pid=pid, start_ticks=start)

    def request_open(self, pid):
        self.check()
        with self.mu:
            b = self.batch
            need(b is not None and pid in self.workers and pid not in b['open'] and
                 procstat(pid)[0] == self.workers[pid] and len(b['open']) < (3 if b['arm'] == 'D' else 1),
                 'invalid or duplicate primary grant')
            window = {'pid': pid, 'open_ns': time.monotonic_ns(), 'close_ns': None}
            if self.instrumented:
                window.update(grant_id=len(b['windows'])+1, start_ticks=self.workers[pid])
            b['windows'].append(window)
            b['open'][pid] = window
            self._event('request_open', pid=pid, at=window['open_ns'], grant_id=window.get('grant_id'))
            return window.get('grant_id')

    def request_close(self, pid, release=None):
        # Closing/draining is permitted even after a guard failure.
        with self.mu:
            b = self.batch
            need(b is not None and pid in b['open'], 'unmatched request window release')
            w = b['open'][pid]
            if self.instrumented:
                need(type(release) is tuple and len(release) == 4 and all(type(v) is int for v in release),
                     'worker did not complete its primary transport')
                grant, start, end, asked = release
                proof = w.get('connected')
                need(grant == w['grant_id'] and proof and proof['ack_ns'] <= start <= end <= asked <= time.monotonic_ns(),
                     'invalid worker request or release interval')
                w.update(request_start_ns=start, transport_end_ns=end, release_requested_ns=asked)
            del b['open'][pid]
            w['close_ns'] = time.monotonic_ns()
            if self.instrumented:
                self._event('worker_transport', pid=pid, grant_id=grant, request_start_ns=start, transport_end_ns=end,
                            release_requested_ns=asked, released_ns=w['close_ns'])
            self._event('request_close', pid=pid, at=w['close_ns'])

    def retire_aborted_grants(self, pids):
        # Called only after parent channels are closed and all children joined.
        # Do not complete the missing transport/release proof on their behalf.
        with self.grant_fence, self.mu:
            b = self.batch
            for pid in pids:
                w = b['open'].pop(pid, None)
                if w is not None:
                    w.update(close_ns=time.monotonic_ns(), aborted=True)
                    self._event('grant_aborted', pid=pid, grant_id=w['grant_id'], at=w['close_ns'])

    def worker_connected(self, pid, packet, *, expected_port=8090):
        from coding_cpu_grant import verify_kernel_socket
        self.check()
        need(type(packet) is tuple and len(packet) == 7 and all(type(v) is int for v in packet),
             'malformed worker connected proof')
        grant, local, peer, fd, inode, cookie, at = packet
        received = time.monotonic_ns()
        w = self.batch['open'].get(pid)
        need(w is not None and grant == w['grant_id'] and not w.get('connected') and
             w['open_ns'] <= at <= received and 0 < local <= 65535 and peer == expected_port and local != peer and
             fd >= 0 and inode > 0 and 0 < cookie < 1 << 64, 'stale, duplicate or invalid worker connected proof')
        def bracket():
            need(procstat(pid)[0] == self.workers[pid] == w['start_ticks'] and
                 os.readlink(_SOCKET_PROC/str(pid)/'ns/net') == os.readlink(_SOCKET_PROC/'self/ns/net') and
                 os.readlink(_SOCKET_PROC/str(pid)/'fd'/str(fd)) == f'socket:[{inode}]',
                 'worker generation, namespace or FD differs')
        bracket()
        verify_kernel_socket(local, peer, inode, cookie)
        bracket()
        with self.mu:
            proof = dict(local_port=local, peer_port=peer, fd=fd, inode=inode, cookie=cookie,
                         at_ns=at, received_ns=received, ack_ns=time.monotonic_ns())
            if 'observed_leg' in w:
                self._match_worker_leg(proof, w['observed_leg'])
                self._event('worker_socket_matched', pid=pid, grant_id=grant, evidence='preceding_fd_census')
            w['connected'] = proof
            self._event('worker_connected', pid=pid, grant_id=grant, start_ticks=w['start_ticks'], proof=proof)

    @staticmethod
    def _match_worker_leg(proof, observed):
        need(all(proof[k] == v for k, v in observed.items()), 'observed worker socket differs from connected proof')

    def observe_leg(self, b, row, pid, start, end):
        with self.mu:
            grants = [w for w in b['windows'] if w['pid'] == pid and w['open_ns'] <= start and
                      (w['close_ns'] is None or w['close_ns'] >= end)]
            need(len(grants) == 1, 'worker socket lacks continuous grant')
            w, = grants
            observed = dict(local_port=row.local[1], peer_port=row.peer[1], inode=row.inode, cookie=row.cookie)
            if row.owners:
                need(len(row.owners) == 1 and row.owners[0][0] == pid, 'ambiguous worker FD')
                observed['fd'] = row.owners[0][1]
            for k, v in w.get('observed_leg', {}).items():
                need(observed.get(k, v) == v, 'worker socket changed within a grant')
            w.setdefault('observed_leg', {}).update(observed)
            if w.get('connected'):
                self._match_worker_leg(w['connected'], observed)
            self._event('worker_socket_matched' if w.get('connected') else 'worker_socket_fd_proven',
                        pid=pid, grant_id=w['grant_id'], start_ns=start, end_ns=end, **observed)
            return bool(w.get('connected'))

    def deferred_transition(self, action, pid, start, end):
        interval = dict(action=action, pid=pid, start_ns=start, end_ns=end)
        self.batch['grant_deferrals'].append(interval)
        self._event('grant_deferred', **interval)

    @staticmethod
    def _final_slots(b):
        # A grant can cover a census while its worker is still awaiting ACK,
        # or while the response is already complete. Neither proves processing.
        for candidate in b['slot_candidates']:
            a, z = candidate['start_ns'], candidate['end_ns']
            touching = [w for w in b['windows'] if w['request_start_ns'] <= z and w['transport_end_ns'] >= a]
            if not all(w['request_start_ns'] <= a and w['transport_end_ns'] >= z for w in touching):
                continue
            pids = {w['pid'] for w in touching}
            n = len(candidate['processing_ids'])
            if len(pids) >= n > b['max_processing_slots'] and pids <= set(candidate['covering_worker_pids']):
                b['max_processing_slots'] = n
                b['slot_proof'] = dict(candidate, covering_worker_pids=sorted(pids),
                                       covering_grant_ids=sorted(w['grant_id'] for w in touching))

    def _check_accounting(self, b):
        fields = ('USER_UNIT', 'UNIT', 'COREDUMP_USER_UNIT', 'UNIT_RESULT', 'SERVICE_RESULT', 'JOB_RESULT',
                  'CPU_USAGE_NSEC', 'MEMORY_SWAP_PEAK', 'MESSAGE_ID', 'INVOCATION_ID', '__MONOTONIC_TIMESTAMP')
        raw = cmd('journalctl', '--user', '-b', '--after-cursor='+b['cursor'], '--no-pager', '-o', 'json',
                  '--output-fields='+','.join(fields), 'SYSLOG_IDENTIFIER=systemd', timeout=10)
        entries = {}
        for line in raw.splitlines():
            rec = json.loads(line)
            unit = next((rec[k] for k in ('USER_UNIT', 'UNIT', 'COREDUMP_USER_UNIT')
                         if isinstance(rec.get(k), str) and rec[k].startswith(self.check_prefix)), None)
            if not unit:
                continue
            need(re.fullmatch(re.escape(self.check_prefix)+r'[0-9a-f]{32}\.service', unit),
                 'unexpected check unit name under run prefix')
            item = entries.setdefault(unit, {'cpu_usage_ns': None, 'swap_peak_bytes': None, 'states': []})
            for k, dst in (('CPU_USAGE_NSEC', 'cpu_usage_ns'), ('MEMORY_SWAP_PEAK', 'swap_peak_bytes')):
                if k in rec:
                    n = int(rec[k])
                    if n != 2**64-1:  # systemd's unset sentinel is not accounting
                        item[dst] = max(item[dst] or 0, n)
            states = [str(rec[k]) for k in ('UNIT_RESULT', 'SERVICE_RESULT', 'JOB_RESULT') if k in rec]
            item['states'].extend(states)
            need(not (item['swap_peak_bytes'] or any('oom' in s.lower() for s in states)),
                 'check cgroup accounting records OOM or swap')
        return {'journal_units': entries, 'short_check_cpu_complete': bool(entries) and
                all(v['cpu_usage_ns'] is not None for v in entries.values()),
                'cpu_source': 'unit accounting; null means unavailable, not zero. Live sampled cpu.stat in guard.jsonl.'}

    def end_batch(self):
        b = self.batch
        need(b is not None and self.leased, 'no measured batch to close')
        result = dict(valid=False, arm=b['arm'], start_ns=b['start_ns'], preset=self.selected,
                      invocation=self.engine['invocation'], terminal=self.terminal)
        try:
            self.check()
            need(not b['open'], 'outstanding request on final verdict')
            self._sample_batch(False)
            self._sample_batch(True)
            with self.batch_io:
                self.check()
                self._idle(self.selected)
                need(self._stable(self.selected)[0] == self.engine and self.terminals == self._terminal_inventory(),
                     'batch ended on a different generation or receipt')
                result['logs'] = [w.read() for w in b['logs']]
                total = self._batch_count(b, result['logs'])
                need(total == len(b['windows']), 'actual backend request delta differs from primary dispatch windows')
                if self.instrumented:
                    need(all(w.get('connected') and w.get('transport_end_ns') and w['close_ns'] is not None
                             for w in b['windows']), 'dispatched grant lacks connected or transport receipt')
                    self._final_slots(b)
                result.update(actual_primary_requests=total, windows=b['windows'],
                              max_processing_slots=b['max_processing_slots'], overlap=b['max_processing_slots'] >= 2,
                              slot_proof=b['slot_proof'], slot_samples=b['slot_samples'],
                              observed_load_samples=b['observed_load_samples'],
                              check_accounting=self._check_accounting(b))
                with self.mu:
                    result['resources'] = {**b['resources'], 'raw': 'guard.jsonl',
                                           'sampled_cpu_seconds': dict(b['resources']['sampled_cpu_seconds'])}
                need(result['resources']['samples'], 'no in-batch host resource evidence')
                need(b['observed_load_samples'] and (not self._samples_slots(b['arm']) or b['slot_samples']),
                     'missing observer samples')
                need(self._checks_empty(), 'sandbox cgroup survived episode joins')
                self.check()
                result['valid'] = True
                self.batch = None
        except BaseException as exc:
            self._fail(exc)
            result['error'] = self.first_error
            if not isinstance(exc, Exception):
                raise
        finally:
            with self.batch_io:
                accept = b.get('accept_monitor')
                if accept is not None:
                    result['accept_evidence'] = dict(received=accept.received, matched=accept.matched,
                                                     degraded=accept.degraded, duplicates=accept.duplicates, released=False)
                    if self.loaded_accept:
                        joins = b['accept_joins']
                        result['accept_evidence'].update(joins=joins,
                            live=sum(j['evidence_kind']=='live_fd' for j in joins),
                            stale_fd=sum(j['evidence_kind']=='stale_fd' for j in joins),
                            router_losses=self.router_evidence.losses-b['router_loss_start'])
                    try:
                        accept.close()
                        result['accept_evidence']['released'] = True
                    except Exception as exc:
                        self._fail(exc)
                        result.update(valid=False, error=self.first_error)
                monitor = b.get('destroy_monitor')
                if monitor is not None:
                    try:
                        if 'destroy_failed_row' in b:
                            result['backend_close_at_teardown'] = destroy_diagnostic(b, b['destroy_failed_row'])
                    finally:
                        monitor.close()
                result.update(windows=b['windows'], max_processing_slots=b['max_processing_slots'],
                              slot_proof=b['slot_proof'], slot_samples=b['slot_samples'])
                if self.instrumented:
                    result['grant_deferrals'] = b.get('grant_deferrals', [])
                if self.selected != SC:
                    result['native_counter'] = dict(baseline=b['base_count'], last_total=b['last_native_total'],
                        delta=b['last_native_total']-b['base_count'], grants=len(b['windows']))
                self.batch = None
            result['end_ns'] = time.monotonic_ns()
            self._event('batch_closed', **result)
        return result

    def _revoke_unmoved(self):
        """Close only our live capability; do not warm, select, or claim restoration."""
        need(self.loaded_accept and self.campaign_token is not None and self.admitted and not self.leased and
             not self.campaign_switch_active and self.selected == IQ and self.engine == self.original['engine'] and
             self.candidate is None and self.entry_terminal == self.terminal and
             self.transition in (None,(IQ,ACCEPT)), 'not an unmoved entry generation')
        a = self.authority
        with locks(shared_switch=False), self.http_lock:
            self._drained()
            need(BOOT.read_text().strip()==self.boot and self._boot_unchanged() and self.router==self.original['router'] and
                 self._router_listener()==self.router and a.authorized(self.campaign_token) and
                 not os.path.lexists(a.PERMIT) and not os.path.lexists(a.DEPLOY) and not any(a.RUN.glob('stock-picker-*')),
                 'unsafe marker revocation: pending authority or router drift')
            session = a.session()
            need(session['owner'] == a.coordinator(os.getpid()) and session['entry']==self.engine and
                 session['router']==self.router and session['campaign_dir']==str(self.root), 'foreign campaign session')
            primary,status = self._stable(IQ)
            inventory = self._terminal_inventory()
            need(primary == self.original['engine'] and not status['busy'] and not status['switch_error'] and
                 receipt(IQ,primary['invocation'],self.boot,inventory)==self.entry_terminal and
                 all(load(TERMINALS/k/'terminal.json').get('passed') is False for k in inventory.keys()-self.terminals.keys()),
                 'changed original stock generation or terminal')
            self._confirm_free_gpu()
            meta = self._metadata(IQ)
            need(self.entry_native_total is not None and self._native_count()==self.entry_native_total,
                 'unaccounted backend requests before marker revocation')
            census = _SocketSample(self, primary, True, False)
            census.moving = None  # strict idle (no readiness clients or transitional cgroups)
            need(not census.run(), 'client connected to original stock at revocation')
            self._drained()
            a.close_session()
            self.campaign_token = None
            return dict(revoked=True, generation=primary, terminal=self.entry_terminal, router=self.router,
                        revision=meta['revision'], retained_failed=sorted(inventory.keys()-self.terminals.keys()),
                        native_total=self.entry_native_total, selected=False, warm_performed=False)

    def finish(self):
        result = {'restored': False, 'actual_preset': None, 'admitted': self.admitted,
                  'first_guard_failure': self.first_error}
        try:
            try:
                fields = dict(s.split('=', 1) for s in (APP/'.engine-state').read_text().splitlines() if '=' in s)
                result['deployed_selection_at_cleanup_entry'] = {k: fields[k] for k in ('ENGINE', 'STRATA_PRESET')}
            except (OSError, KeyError):
                result['deployed_selection_at_cleanup_entry'] = None
            # Failure to establish admission authority NEVER authorizes a chat or a switch.
            if self.key and self.router and self._router_listener() == self.router:
                s = self._status()
                result.update(actual_preset=s['preset'], picker_busy=s['busy'], switch_error_present=bool(s['switch_error']))
            need(self.admitted, 'admission deferred or not completed; no restoration attempted')
            self._drained()
            need(not self.leased, 'measurement leases have not been released')
            result['owned_work_drained'] = True
            if not self.allow_switch:
                need(result['actual_preset'] == self.initial_preset and self.engine == self.original['engine']
                     and self.terminal == self.entry_terminal and not result['picker_busy']
                     and not result['switch_error_present'], 'unsafe cleanup: fixed entry identity changed')
            self.check()
            need(self.transition is None and self.original['boot'] == BOOT.read_text().strip() and
                 self._boot_unchanged(), 'unsafe restoration: ownership/boot configuration changed')
            # _prepare verifies exclusive idle including socket peers, physical ownership,
            # current retained terminal and generation before any deliberate selection.
            if self.loaded_accept:
                self.transition_policy.begin_return()
            proof = self.prepare(self.original['preset'])
            with locks(shared_switch=False):
                same, status = self._stable(self.original['preset'])
                need(same == self.engine and boot_config() == self.original['boot_config'],
                     'final engine or boot configuration changed')
                self._idle(self.selected)
                if self.instrumented:
                    slots = clean_slots(self._http(8080, '/slots'))
                    need(not any(s['is_processing'] for s in slots), 'final IQ3 slots are not idle')
                    result.update(slots=slots, router=self.router, boot=self.boot, boot_config=self.original['boot_config'])
                self._drained()
                if self.loaded_accept and self.campaign_token is not None:
                    self.authority.close_session()
                    self.campaign_token = None
                    result['session_closed'] = True
                if self.revision_check:
                    result['revision'] = proof['metadata']['revision']
            result.update(restored=True, actual_preset=status['preset'], picker_busy=status['busy'],
                          terminal=proof['terminal'], verified_answer=proof['warm'], generation=same,
                          selected_during_cleanup=proof['switched'], boot_unchanged=True, locks_free=True)
        except BaseException as exc:
            result['reason'] = str(exc) if isinstance(exc, GuardError) else 'restoration unverified: '+type(exc).__name__
            if self.instrumented and self.admitted:
                # Report passive cleanup facts independently of the failed cell.
                # Neither a free lock nor an intact unit authorizes another prompt.
                try:
                    with locks(shared_switch=False):
                        result['boot_unchanged'] = (BOOT.read_text().strip() == self.original['boot'] and
                                                    boot_config() == self.original['boot_config'])
                        preset = result.get('actual_preset') if self.qualification else self.initial_preset
                        need(preset in MODELS, 'unknown cleanup selection')
                        unit = engine_unit(preset)
                        result['generation'] = binding(units(unit)[unit])
                    result['locks_free'] = True
                except Exception as passive:
                    result['passive_cleanup_error'] = (str(passive) if isinstance(passive, GuardError)
                                                        else type(passive).__name__)
                try:
                    self._drained()
                    result['owned_work_drained'] = True
                except Exception:
                    result['owned_work_drained'] = False
                if self.loaded_accept and self.campaign_token is not None:
                    try:
                        result['unmoved_session_revocation'] = self._revoke_unmoved()
                        result['session_closed'] = True
                    except Exception as revoke_error:
                        result['unmoved_session_revocation'] = dict(revoked=False,
                            reason=str(revoke_error) if isinstance(revoke_error,GuardError) else type(revoke_error).__name__)
            # A failed POST may still have affected selection. Do not use the previous
            # cached selection, retry the POST or send a prompt into an unowned generation.
            if self.key and self.router:
                try:
                    need(self._router_listener() == self.router, 'unverified picker generation')
                    s = self._status()
                    result.update(actual_preset=s['preset'], picker_busy=s['busy'], switch_error_present=bool(s['switch_error']))
                except Exception:
                    result['actual_preset'] = None
        finally:
            with ExitStack() as cleanup:
                if self.owner:
                    cleanup.callback(self.owner.close)
                if self.stream:
                    cleanup.callback(self.stream.close)
                try:
                    self.stop.set()
                    for t in self.threads:
                        t.join(12)
                    if self.instrumented:
                        result['observer_stopped'] = all(not t.is_alive() for t in self.threads)
                    if self.paging is not None:
                        need(all(not t.is_alive() for t in self.threads), 'observer failed to stop')
                        self._host()
                except Exception as exc:
                    self._fail(exc)
                finally:
                    rx = self.router_evidence
                    if rx is not None:
                        result['router_evidence'] = dict(received=rx.received, matched=rx.matched, released=False)
                        try:
                            rx.close()
                            result['router_evidence']['released'] = True
                        except Exception as exc:
                            self._fail(exc)
                    self.key = None
                    self.private_key = self.campaign_token = None
                if self.first_error:
                    result.update(restored=False, first_guard_failure=self.first_error)
                if self.qualification:
                    result['transitions'] = self.transition_policy.receipts
                if self.loaded_accept and self.host_counters_start and self.host_counters_end:
                    result['kernel_counter_deltas'] = {k:v-self.host_counters_start[k] for k,v in self.host_counters_end.items()}
                self._event('finished', **result)
                self.stream = None
        return result
