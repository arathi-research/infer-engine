"""Offline replay of a single successful native parity transient.

The controller authenticates the files and the surrounding window. The worker
only records some checks via successful transitions: in particular, a positive
release count attests to an empty listener and GPU inventory, and the final
receipt follows wait(), drain, end_unit() and the output write.
"""
import json
from math import isfinite
from pathlib import Path
import re

import deep256_campaign_guard as guard
from native_worker import (MAX_OUTPUT, properties, trial_seconds, _ARM_NAMES,
                           _bound_canary_command, _bound_session_command, _has_session_option)

_PHASES = ('startup', 'R', 'initializing', 'G', 'running', 'D')
_GIB = 1 << 30


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def _time(value):
    return type(value) in (float, int) and isfinite(value) and value > 0


def _pairs(pairs):
    row = {}
    for key, value in pairs:
        _need(key not in row, 'duplicate native proof field')
        row[key] = value
    return row


def _finite(value):
    number = float(value)
    _need(isfinite(number), 'nonfinite native proof value')
    return number


def _records(folder, name, *, single=False):
    rows = []
    with (folder / name).open(encoding='utf-8', newline='') as stream:
        for line in stream:
            _need(line.endswith('\n'), 'unterminated native proof file')
            _need(not single or not rows, 'invalid native proof record count')
            row = json.loads(line, object_pairs_hook=_pairs, parse_float=_finite, parse_constant=_finite)
            _need(isinstance(row, dict), 'invalid native proof record')
            rows.append(row)
    _need(rows, 'empty native proof file')
    return rows[0] if single else rows


def _arg(args, name):
    _need(args.count(name) == 1 and args.index(name) + 1 < len(args), 'unbound native worker argument')
    return args[args.index(name) + 1]


def _command(folder, binary, argv, unit, *, track):
    _need(folder.is_absolute() and folder.name in _ARM_NAMES and binary.is_absolute() and
          isinstance(argv, list) and all(isinstance(arg, str) and '\0' not in arg for arg in argv) and
          argv.count('--guarded') == 1 and
          (track == guard.NATIVE_CANARY or Path(_arg(argv, '--requests-file')).is_absolute()),
          'invalid native parity invocation')
    if track == guard.NATIVE_CANARY:
        _need(_bound_canary_command(folder, binary, argv), 'invalid native canary invocation')
    elif track in guard.NATIVE_SESSIONS or _has_session_option(argv):
        _need(_bound_session_command(folder, binary, argv, track=track), 'invalid native session invocation')
    elif track == guard.NATIVE_PREFILL:
        _need(binary == folder.parent.parent / 'infer-engine' and
              argv[-6:] == ['--prefill-mode', 'verifier' if folder.name[0] == 'A' else 'batched',
                            '--study-file', str(folder / 'study.jsonl'), '--study-id',
                            _arg(argv, '--study-id')] and
              argv[-9:-6] == ['--requests-file', str(folder.parent.parent / 'requests.json'), '--guarded'] and
              all(argv.count(option) == 1 for option in ('--prefill-mode', '--study-file', '--study-id')) and
              '--boundary-file' not in argv and '--boundary-id' not in argv and
              re.fullmatch('[0-9a-f]{64}', _arg(argv, '--study-id')), 'invalid native prefill invocation')
    else:
        _need(track == guard.NATIVE_PARITY and '--prefill-mode' not in argv and '--study-id' not in argv and
              '--study-file' not in argv and
              _arg(argv, '--boundary-file') == str(folder / 'boundary.jsonl') and
              re.fullmatch('[0-9a-f]{64}', _arg(argv, '--boundary-id')), 'invalid native parity invocation')
    return ['systemd-run', '--user', '--quiet', '--pipe', '--collect', '--wait', '--unit=' + unit,
            '--working-directory=' + str(folder), *('--property=' + p for p in properties(track)),
            '/usr/bin/env', '-i', 'HOME=' + str(folder), 'PATH=/usr/bin:/bin',
            'CUDA_VISIBLE_DEVICES=0', 'CUDA_DEVICE_ORDER=PCI_BUS_ID', str(binary), *argv]


def _owner(record, boot):
    owner, identity = record['owner'], record['identity']
    group, unit = owner['group'], owner['unit']
    _need(isinstance(boot, str) and bool(boot) and owner['boot'] == identity['boot_id'] == boot and
          re.fullmatch(r'deep256-[0-9a-f]{20}\.service', unit) and
          re.fullmatch('[0-9a-f]{32}', owner['invocation']) and _int(owner['inode'], 1) and
          group.startswith('/') and group.endswith('/' + unit) and '\0' not in group and
          all(part not in ('', '.', '..') for part in group.split('/')[1:]) and
          _int(identity['pid'], 1) and _int(identity['starttime'], 1), 'unbound native worker owner')
    return owner, identity['pid']


class _Timeline:
    def __init__(self):
        self.previous = None
        self.samples = 0
        self.min_gpu = self.min_available = None

    def memory(self, mem):
        ns, stamp = mem['end_ns'], mem['monotonic']
        gpu, available = mem['gpu_free_mib'], mem['mem_available_bytes']
        _need(_int(ns, 1) and _time(stamp) and stamp == ns / 1e9 and
              isinstance(mem['at'], str) and bool(mem['at']) and _int(gpu) and _int(available) and
              all(_int(mem[k]) for k in ('pswpin', 'pswpout', 'oom_kill')), 'invalid native memory sample')
        prev = self.previous
        if prev is not None:
            _need(ns > prev['end_ns'] and mem['pswpin'] >= prev['pswpin'] and
                  mem['pswpout'] == prev['pswpout'] and mem['oom_kill'] == prev['oom_kill'],
                  'unsafe native host counter continuity')
        self.previous = mem
        self.samples += 1
        self.min_gpu = gpu if self.min_gpu is None else min(self.min_gpu, gpu)
        self.min_available = available if self.min_available is None else min(self.min_available, available)
        return stamp

    def observation(self, row, previous):
        stamp = self.memory(row['memory'])
        observed = row['observed']
        _need(_time(row['at']) and _time(observed) and previous < stamp <= observed,
              'invalid native observation order')
        return stamp, observed


def _floor(mem, gib):
    return mem['gpu_free_mib'] >= 1536 and mem['mem_available_bytes'] >= gib * _GIB


def _group(cg, owner, device):
    _need(cg['status'] == 'observed' and all(cg[k] == owner[k] for k in ('group', 'invocation', 'inode')) and
          _int(cg['inode'], 1) and _int(cg['device']) and (device is None or cg['device'] == device) and
          _int(cg['populated']) and cg['populated'] <= 1,
          'native cgroup identity or state changed')
    counters = (cg['memory.swap.current'], cg['memory.stat']['pswpin'], cg['memory.stat']['pswpout'],
                cg['memory.events']['oom'], cg['memory.events']['oom_kill'])
    _need(cg['memory.swap.max'] == '0' and all(type(n) is int and n == 0 for n in counters) and
          _int(cg['memory.current']) and cg['memory.current'] <= 53 * _GIB,
          'native cgroup limit or counters violated')
    return cg['device']


def _safety(rows, timeline, first, owner, pid, load, output):
    previous, first_sample, device = first, None, None
    phase_index = 0
    checkpoints = []
    for row in rows:
        phase = row['phase']
        _need(phase in _PHASES, 'unknown native checkpoint')
        index = _PHASES.index(phase)
        _need(index >= phase_index, 'misordered native checkpoint')
        phase_index = index
        stamp, observed = timeline.observation(row, previous)
        _need(_floor(row['memory'], 8) and (first_sample is None or observed - previous <= 3),
              'unsafe or missing native live observation')
        if first_sample is None:
            first_sample = stamp, observed
        if phase == 'startup':
            _need('cg' not in row and 'pids' not in row, 'unexpected owner during native startup')
        else:
            cg, pids = row['cg'], row['pids']
            device = _group(cg, owner, device)
            allowed = ([], [pid]) if phase == 'initializing' else (([],) if phase == 'R' else ([pid],))
            _need(cg['populated'] == 1 and isinstance(pids, list) and all(_int(p, 1) for p in pids) and
                  pids in allowed, 'unattributed native worker device or cgroup')
        if phase in ('R', 'G', 'D'):
            checkpoints.append(phase)
        if phase == 'G':
            _need(observed <= load, 'invalid native load time')
        elif phase == 'running':
            _need(load <= stamp and observed <= output, 'invalid native running time')
        elif phase == 'D':
            _need(previous <= output <= stamp, 'invalid native output time')
        previous = observed
    _need(checkpoints == ['R', 'G', 'D'], 'incomplete native checkpoint sequence')
    return first_sample, previous, device


def _drain(rows, timeline, last_live, owner, pid, device):
    previous, earliest_tick = last_live, None
    count, gone = 0, False
    for row in rows:
        stamp, observed = timeline.observation(row, previous)
        # The producer spaces tick starts by a second, not observation ends.
        # Each tick precedes its telemetry and follows the previous observation.
        if earliest_tick is None:
            earliest_tick, latest_first_tick = previous, stamp
        else:
            earliest_tick = max(previous, earliest_tick + 1)
        _need(earliest_tick <= stamp and earliest_tick < latest_first_tick + 30,
              'invalid native drain sampling cadence')
        previous = observed
        cg, unit = row['cg'], row['unit']
        _need(unit['InvocationID'] in ('', owner['invocation']) and unit['ControlGroup'] in ('', owner['group']) and
              unit['MainPID'] in ('0', str(pid)) and unit['LoadState'] in ('loaded', 'not-found') and
              isinstance(unit['ActiveState'], str) and bool(unit['ActiveState']), 'replacement during native drain')
        if cg['status'] == 'gone':
            _need(cg['group'] == owner['group'] and cg['invocation'] == owner['invocation'] and
                  'populated' not in cg, 'unbound native cgroup disappearance')
            gone = True
        else:
            _need(not gone, 'native cgroup reappeared during drain')
            _group(cg, owner, device)

        step = row['count']
        clean = (unit['ActiveState'] == 'inactive' and unit['MainPID'] == '0' and not unit['ControlGroup'] and
                 not cg.get('populated') and _floor(row['memory'], 52))
        _need(_int(step) and count < 10 and (step == 0 or (step == count + 1 and clean)),
              'unsubstantiated native clean drain sample')
        count = step
    _need(count == 10 and gone, 'incomplete native drain')
    return previous


def verify(folder: Path, binary: Path, argv: list[str], binary_sha: str, boot: str, *, track: str) -> dict:
    """Return private owner IDs and bounded resource metadata, or raise ValueError."""
    try:
        owner, pid = _owner(_records(folder, 'owner.json', single=True), boot)
        request = _records(folder, 'request.json', single=True)
        _need(re.fullmatch('[0-9a-f]{64}', binary_sha) and request['binary_sha256'] == binary_sha and
              request['command'] == _command(folder, binary, argv, owner['unit'], track=track), 'unbound native worker command')
        timeline = _Timeline()
        first = timeline.memory(request['before'])
        _need(_floor(request['before'], 8), 'unsafe native admission sample')

        session = track in guard.NATIVE_SESSIONS
        rows = 5
        if track == guard.NATIVE_CANARY:
            from native_canary_inputs import NROWS
            rows = NROWS
        elif track in (guard.NATIVE_RELEASE, guard.NATIVE_TAIL):
            from native_release_inputs import NROWS
            rows = NROWS
        elif track == guard.NATIVE_LONG:
            from native_long_inputs import NROWS
            rows = NROWS
        elif session:
            from native_session_inputs import NROWS
            rows = NROWS
        receipt = _records(folder, 'receipt.json', single=True)
        size = receipt['bytes']
        load, output, elapsed = (receipt[key] for key in ('load_at', 'output_at', 'elapsed_s'))
        _need(type(receipt['rc']) is int and receipt['rc'] == 0 and
              type(receipt['rows']) is int and receipt['rows'] == rows and _int(size, 3 * rows) and size <= MAX_OUTPUT and
              all(_time(x) for x in (load, output, elapsed, receipt['load_and_generate_s'])) and load < output and
              receipt['load_and_generate_s'] == output - load, 'unsuccessful native worker receipt')
        (first_sample, first_live), last_live, device = _safety(_records(folder, 'safety.jsonl'), timeline, first,
                                                               owner, pid, load, output)
        last = _drain(_records(folder, 'release.jsonl'), timeline, last_live, owner, pid, device)
        # The launch starts before its first sample, at most three seconds
        # before its first observation. D is observed before the ticket's grant
        # deadline, and the elapsed receipt is taken after the last drain row.
        _need(max(first, first_live - 3, last - elapsed) <= first_sample and
              last_live - first_sample < trial_seconds(track), 'inconsistent native launch or exit timing')
        proof = dict(invocation=owner['invocation'], unit=owner['unit'], first=float(first), last=float(last),
                     samples=timeline.samples, min_gpu_mib=timeline.min_gpu,
                     min_available_bytes=timeline.min_available, bytes=size)
        if session:
            proof['load_and_generate_s'] = receipt['load_and_generate_s']
        return proof
    except (OSError, KeyError, TypeError, AttributeError, OverflowError, RecursionError, UnicodeError,
            json.JSONDecodeError):
        raise ValueError('invalid native proof evidence') from None
