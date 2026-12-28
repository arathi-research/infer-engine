"""Read-only evidence for a stopped CUDA comparison, never a run authorization."""
import hashlib
import json
from pathlib import Path
import re

import deep256_campaign_guard as guard
import deep256_nano_guard as safety

from deep256_campaign_guard import require
from deep256_nano_guard import picker_paging as paging


TRACK = 'cuda-down'
ORDER = ('phase0_control', 'phase0_split', 'phase2')
GAP = 3 * paging.SECOND
# This is the one pre-receipt probe whose post-exit diagnostic was reviewed.
# Its paging exception follows both wait()==0 and the empty stdout check.
LEGACY_DEVICE = 'dae8503284e71f90812f59396458851e698e3797ddd75a81b2df8278c75da496'


def _successful_exit(plan, reservation, finish):
    directory = Path(plan['campaign'])
    guard.private(directory, Path(plan['run']).parent)
    log = directory/'cuda-stop.log'
    guard.owned(log, mode=0o400)
    drivers = [path for path, binding in plan['inputs'].items()
               if Path(path).name == 'deep256_campaign_device.py' and binding['sha'] == LEGACY_DEVICE]
    require(len(drivers) == 1, 'not the reviewed pre-receipt CUDA driver')
    lines = log.read_text().splitlines()
    reports = [json.loads(line) for line in lines if line.startswith('{') and '"observer"' in line]
    require(len(reports) == 1, 'missing supervisor handback')
    report = reports[0]
    require(report['owner']['boot_id'] == report['observer']['boot_id'] == reservation['boot']
            and report['passed'] is True and report['errors'] == [] and report['target'] == plan['cfg']['model_name']
            and reservation['at'] <= report['monotonic'] <= finish['at'], 'unrelated supervisor handback')
    errors = [line for line in lines if line.startswith('deep256_host.Blocked:')]
    require(errors == ['deep256_host.Blocked: paging during CUDA diagnostic']
            and lines[-1] == 'RuntimeError: unsafe return or overrun: GPU campaign stopped'
            and f'  File "{drivers[0]}", line 178, in _probe' in lines
            and '    raw = _probe(win, ORDER[2], validate)' in lines,
            'no evidence of clean CUDA exit before the stop')


def predecessor(directory, *, history=()):
    """Called under locked() after replay. Follow only the reserved plan hashes."""
    review, *rows = [json.loads(line) for line in (directory/'remainder.jsonl').read_text().splitlines()]
    for name in history:
        reservation, finish = _Evidence(directory).rows(name+'.jsonl')
        require(reservation['track'] == finish['track'] == name and finish['restored'] is True and
                finish['outcome'] in ('completed', 'rejected'), 'invalid policy handback')
        rows.extend((reservation, finish))
    owner = _Evidence(directory.parent/review['run']).sealed('comparison/restored.json')
    for reservation in rows[::2]:
        issue = reservation['issue']
        matches = []
        for run in directory.parent.glob(f'public-{issue}-????????'):
            if not (run/'plan.json').exists():
                continue
            guard.private(run, directory.parent, issue)
            evidence = _Evidence(run)
            plan = evidence.sealed('plan.json')
            if guard.digest(plan) == reservation['plan']:
                require(plan['run'] == str(run) and plan['campaign'] == str(directory)
                        and plan['issue'] == issue and plan['track'] == reservation['track'],
                        'prior reservation identity drift')
                matches.append(evidence)
        require(len(matches) == 1, 'missing or duplicated prior reservation')
        evidence, = matches
        require(evidence.sealed('comparison/before.json') == owner, 'stock generation drift between windows')
        verified = evidence.sealed('comparison/verified.json')
        if verified['restarted']:
            after = _owner(evidence.sealed('comparison/restored.json'), review['boot'])
            require(after['invocation'] != owner['invocation'] and after['unit'] == owner['unit']
                    and after['group'] == owner['group'], 'wrong prior handback')
            owner = after
        require(verified['idle'] is True and type(verified['restarted']) is bool and verified['owner'] == owner,
                'unverified prior generation')
    return owner


class _Evidence:
    def __init__(self, run):
        self.run = run
        self.files = {}

    def read(self, name, mode=0o400):
        path = self.run / name
        guard.owned(path, mode=mode)
        raw = path.read_bytes()
        self.files[name] = hashlib.sha256(raw).hexdigest()
        return raw

    def sealed(self, name):
        return json.loads(self.read(name))

    def rows(self, name):
        raw = self.read(name, mode=0o600)
        require(raw.endswith(b'\n'), 'incomplete stopped CUDA journal')
        return [json.loads(line) for line in raw.splitlines()]


def _owner(row, boot=None):
    require(isinstance(row['unit'], str) and bool(row['unit']) and
            row['group'].startswith('/') and row['group'].endswith('/' + row['unit']) and
            re.fullmatch('[0-9a-f]{32}', row['invocation']) and
            type(row['inode']) is int and row['inode'] > 0 and
            (boot is None or row['boot'] == boot), 'invalid stopped CUDA owner')
    return row


def _restart(evidence, boot):
    """Prove process replacement, not final verification or timing eligibility."""
    before = _owner(evidence.sealed('comparison/before.json'), boot)
    after = _owner(evidence.sealed('comparison/restored.json'), boot)
    require(after['unit'] == before['unit'] and after['group'] == before['group'] and
            after['invocation'] != before['invocation'], 'stock restoration not verified')
    log, = evidence.rows('ledger.jsonl')
    require(log['event'] == 'restored' and log['owner'] == after, 'stock restoration journal disagrees')
    router = _owner(evidence.sealed('comparison/router-before.json'))
    resumed = _owner(evidence.sealed('comparison/router-after.json'))
    require(router['unit'] == resumed['unit'] and router['group'] == resumed['group'] and
            router['invocation'] != resumed['invocation'], 'router restoration not verified')
    return before, after


def _restored(evidence, boot):
    before, after = _restart(evidence, boot)
    verified = evidence.sealed('comparison/verified.json')
    require(verified['owner'] == after and verified['restarted'] is True and verified['idle'] is True,
            'stock restoration not verified')
    return before, after


class _Host:
    def __init__(self, row, boot, elapsed, *, clean=False):
        self.base, self.last = base, last = row['baseline'], row['last']
        require(row['policy_id'] == paging.POLICY_ID and row['policy_digest'] == paging.POLICY_DIGEST and
                row['max_gap_ns'] == GAP and paging.valid(base) and paging.valid(last) and
                base['boot'] == last['boot'] == boot and row['violations'] == [],
                'host observer missing or unsafe')
        self.end = base['end_ns']
        self.in_pages = base['pswpin']
        self.total = last['pswpin'] - self.in_pages
        size, samples, worst, warnings = (row[k] for k in ('page_size', 'samples', 'max_elapsed_ns', 'warning_intervals'))
        span = last['end_ns'] - self.end
        # CLOCK_BOOTTIME ledger and monotonic observer have different origins;
        # their durations should agree within the permitted sampling gap.
        require(all(type(n) is int and n > 0 for n in (size, samples, worst)) and
                type(warnings) is int and warnings >= 0 and
                0 < worst < GAP and worst <= span <= samples * worst and
                abs(span / paging.SECOND - elapsed) < GAP / paging.SECOND,
                'host observer sampling gap')
        peak, interval = row['peak_window_bytes'], row['peak_interval_bytes']
        total = self.total * size
        if clean:
            require(row['warning'] is False and last['oom_kill'] == base['oom_kill'] and
                    last['pswpout'] == base['pswpout'] and
                    all(type(n) is int and n == 0 for n in (self.total, row['swap_in_pages'], row['swap_out_pages'],
                                                            warnings, peak, interval)), 'paging during native probe')
            return
        # Conservatively bound the entire tail, not just one rolling window.
        require(last['pswpout'] == base['pswpout'] and last['oom_kill'] == base['oom_kill'] and
                type(row['swap_out_pages']) is type(row['swap_in_pages']) is int and
                row['swap_out_pages'] == 0 and row['swap_in_pages'] == self.total and
                row['warning'] is True and warnings <= min(samples, self.total) and
                all(type(n) is int and n % size == 0 for n in (peak, interval)) and
                0 < interval <= peak <= total <= interval * warnings and
                interval + (warnings - 1) * size <= total < 1 << 30,
                'host paging was not a bounded inbound warning')

    def sample(self, row, *, late=False, gap=None):
        require(paging.valid(dict(row, boot=self.base['boot'])), 'invalid stopped CUDA counters')
        stamp, pages = row['end_ns'], row['pswpin']
        require(self.end < stamp < self.last['end_ns'] and (gap is None or stamp - self.end < gap),
                'missing or unordered stopped CUDA sample')
        require(row['pswpout'] == self.base['pswpout'] and row['oom_kill'] == self.base['oom_kill'] and
                self.in_pages <= pages <= self.last['pswpin'] and (late or pages == self.base['pswpin']),
                'paging before proven CUDA exit or unsafe counter change')
        self.end, self.in_pages = stamp, pages


def _inactive(unit, owner):
    return (unit['ActiveState'] == 'inactive' and unit['MainPID'] == '0' and unit['ControlGroup'] == '' and
            unit['InvocationID'] in ('', owner['invocation']))


def _stock_release(evidence, owner, host):
    stop, *rows = evidence.rows('comparison/release.jsonl')
    require(stop['owner'] == owner and guard._time(stop['stopped']) and len(rows) == 10,
            'stock release not proven')
    for i, row in enumerate(rows, 1):
        require(type(row['count']) is int and row['count'] == i and row['drained'] is True and
                _inactive(row['unit'], owner) and
                row['gpu'] == row['sockets'] == [] and row['memory']['mem_available_bytes'] >= 52 << 30 and
                row['paging']['violations'] == [] and row['paging']['warning'] is False, 'unclean stock release')
        host.sample(row['memory'], gap=GAP if i > 1 else None)


def _probe(evidence, spec, name, boot, host, *, expected_log=b''):
    prefix = 'comparison/' + name + '/'
    binding = evidence.sealed(prefix + 'owner.json')
    owner, identity = _owner(binding['owner'], boot), binding['identity']
    pid = identity['pid']
    require(re.fullmatch(r'deep256-[0-9a-f]{20}\.service', owner['unit']) and identity['boot_id'] == boot and
            type(pid) is int and pid > 1 and type(identity['starttime']) is int and identity['starttime'] > 0,
            'unattributed stopped CUDA probe')
    request, probe = evidence.sealed(prefix + 'request.json'), spec['probes'][name]
    properties = spec['properties']
    start = ['systemd-run', '--user', '--quiet', '--collect', '--wait', '--pipe', '--unit=' + owner['unit'],
             '--working-directory=' + probe['cwd']]
    command, end = request['command'], len(start) + len(properties)
    require(properties['MemorySwapMax'] == '0' and command[:len(start)] == start and
            sorted(command[len(start):end]) == sorted('--property=' + k + '=' + v for k, v in properties.items()) and
            command[end:] == probe['argv'] and request['before']['gpu_free_mib'] >= 4096 and
            request['before']['mem_available_bytes'] >= 9 << 30 and
            evidence.read(prefix + 'device.log', 0o600) == expected_log,
            'unbound or unsuccessful stopped CUDA probe request')
    host.sample(request['before'])
    stages = ['R', 'initializing', 'G', 'running', 'D']
    rows = evidence.rows(prefix + 'safety.jsonl')
    phases = [row['phase'] for row in rows]
    indices = [stages.index(phase) for phase in phases]
    require([p for p in phases if p in ('R', 'G', 'D')] == ['R', 'G', 'D'] and
            indices == sorted(indices), 'incomplete CUDA checkpoint sequence')
    for row in rows:
        allowed = ([], [pid]) if row['phase'] == 'initializing' else (([],) if row['phase'] == 'R' else ([pid],))
        mem, cg = row['memory'], row['cg']
        require(row['pids'] in allowed and cg['populated'] == 1 and mem['gpu_free_mib'] >= 1536 and
                mem['mem_available_bytes'] >= 8 << 30, 'unclean CUDA checkpoint')
        safety.worker(cg, owner)
        host.sample(mem, gap=GAP)
    rows = evidence.rows(prefix + 'release.jsonl')
    require(len(rows) == 10, 'CUDA release not proven')
    for i, row in enumerate(rows, 1):
        cg, mem = row['cg'], row['memory']
        require(type(row['count']) is int and row['count'] == i and _inactive(row['unit'], owner) and
                cg['status'] == 'gone' and
                cg['group'] == owner['group'] and cg['invocation'] == owner['invocation'] and
                not cg.get('populated') and mem['gpu_free_mib'] >= 1536 and mem['mem_available_bytes'] >= 52 << 30,
                'unclean CUDA release')
        # A D checkpoint still had the device PID. Only the first inactive,
        # gone-cgroup drain sample establishes an unchanged post-exit anchor.
        host.sample(mem, late=name == 'phase2' and i > 1, gap=GAP)
    if name != 'phase2':
        receipt = evidence.sealed(prefix + 'receipt.json')
        require(receipt['rc'] == 0 and 0 < receipt['bytes'] <= probe['stdout_max_bytes'] and
                guard._time(receipt['elapsed_s']), 'full-phase CUDA receipt rejected')
        host.sample(receipt['after'], gap=GAP)
    return owner


def verify(run: Path, reservation, finish, boot: str) -> str:
    """Bind historical safety receipts without replaying, scoring or altering the stopped run."""
    try:
        issue = reservation['issue']
        guard.private(run, run.parent, issue)
        evidence = _Evidence(run)
        plan = evidence.sealed('plan.json')
        spec = plan['spec']
        require(bool(boot) and reservation['boot'] == finish['boot'] == boot and
                reservation['track'] == finish['track'] == plan['track'] == TRACK and
                type(issue) is type(finish['issue']) is type(plan['issue']) is int and
                issue == finish['issue'] == plan['issue'] and plan['run'] == str(run) and
                reservation['event'] == 'reserve' and finish['event'] == 'finish' and
                finish['prev'] == guard.digest(reservation) and reservation['plan'] == guard.digest(plan) and
                reservation['seconds'] == plan['seconds'] == guard.CAPS[TRACK] and
                guard._time(reservation['at']) and guard._time(finish['at']) and guard._time(finish['elapsed']) and
                0 < finish['elapsed'] == finish['at'] - reservation['at'] <= reservation['seconds'] and
                finish['restored'] is True and finish['outcome'] == 'unsafe', 'wrong stopped CUDA reservation')
        require(plan['paging'] == paging.POLICY_DIGEST and plan['profile'] == spec['profile'] == 'SOLO' and
                plan['cfg']['model_name'] == 'qwen4-strata-256k' and spec['serving'] is False and
                tuple(spec['order']) == ORDER, 'wrong stopped CUDA plan')
        for name in ('decision.json', 'comparison/events.jsonl', 'comparison/device.json',
                     'comparison/phase2/receipt.json'):
            require(not (run / name).is_symlink() and not (run / name).exists(), 'accepted timing evidence present')
        _successful_exit(plan, reservation, finish)
        guard.owned(run / 'comparison', mode=0o700, directory=True)
        before, after = _restored(evidence, boot)
        host = _Host(evidence.sealed('comparison/paging.json'), boot, finish['elapsed'])
        _stock_release(evidence, before, host)
        parity = evidence.sealed('comparison/phase0.json')
        require(parity['passed'] is True and parity['symbols'] == spec['symbols'], 'full-phase CUDA parity not verified')
        owners = [before, after]
        for name in ORDER:
            guard.owned(run / 'comparison' / name, mode=0o700, directory=True)
            owners.append(_probe(evidence, spec, name, boot, host))
        require(len({owner['invocation'] for owner in owners}) == len(owners) and
                len({owner['unit'] for owner in owners[1:]}) == len(owners) - 1,
                'reused stopped CUDA generation')
        return guard.digest(dict(protocol='stopped-cuda-handoff-v1', reservation=reservation, finish=finish,
                                 files=evidence.files))
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        raise RuntimeError('missing or malformed stopped CUDA evidence') from None
