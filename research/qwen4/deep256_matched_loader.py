"""Offline compatibility screen for a separately authorized matched loader bracket.

Skipping one MADV_HUGEPAGE request is not a global THP disable, nor proof of
page size. Historical paging remains unsafe regardless of this screen.
"""
import mmap
from pathlib import Path

import deep256_arena_envelope as envelope
import deep256_arena_native as arena_native
import deep256_arena_stop as stop
import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_panel import need

SLOTS = 9379
PREVIOUS_CONTROL_SLOTS = 9398
RESERVE_MIB = 2048
_BLOB = 1703936
_THP = 'transparent huge pages skipped (STRATA_NO_ARENA_THP)'
_ALLOCATOR = 'b5c25e92ad63b09d3fad20ad4ba873f755cd71d0d851a35d7805741ea53f7ba2'
_PROGRAM = '47301dfbd79d5e8eb564fe689c5f3021a0a11945e64147d6216cc6881401809d'


def _arg(args, name, value):
    need(args.count(name) == 1, 'missing or duplicated configuration option')
    i = args.index(name)
    need(i + 1 < len(args) and args[i + 1] == value, 'different configuration option')
    return i + 1


def pair(stock_cfg):
    need(isinstance(stock_cfg, dict) and isinstance(stock_cfg.get('args'), list) and
         all(isinstance(x, str) for x in stock_cfg['args']) and stock_cfg.get('extra_env') == {},
         'invalid stock configuration')
    args = stock_cfg['args']
    cache = _arg(args, '--expert-cache', 'auto')
    _arg(args, '--vram-reserve-mib', '2048')
    _arg(args, '--ple-io', 'ram')
    need(args.count('--resident-experts') == 1 and
         not any(x == '--mmap-experts' or x.startswith('--expert-cache=') or
                 x.startswith('--vram-reserve-mib=') or x.startswith('--resident-experts=')
                 for x in args), 'unexpected backing or cache options')
    fixed = args.copy()
    fixed[cache] = str(SLOTS)
    control = dict(stock_cfg, args=fixed, extra_env={})
    candidate = dict(stock_cfg, args=[x for x in fixed if x != '--resident-experts'],
                     extra_env={'STRATA_NO_ARENA_THP': '1'})
    return control, candidate


def native(text, rows, *, candidate: bool):
    result = arena_native.native(text, rows, candidate=candidate, explicit_slots=SLOTS)
    lines = [' '.join(line.split()) for line in text.splitlines()]
    arena_lines = [line for line in lines if line.startswith('strata generate: expert arena:')]
    skipped = (len(arena_lines) == 1 and sum(line.count(_THP) for line in lines) == 1 and
               arena_lines[0].endswith('; ' + _THP))
    if candidate and (not skipped or any('transparent huge pages requested' in line for line in lines)):
        result['reasons'].append('arena THP request opt-out not established')
    if not candidate and any(_THP in line for line in lines):
        result['reasons'].append('unexpected THP opt-out in control')
    result['thp_skipped'] = skipped
    result['matched'] = not result['reasons']
    return result


def _memory(audits):
    # From each complement high-water mark, budget a whole arena without
    # credit for replacing the complement and allow for 19 fewer GPU slots.
    # The earlier full-backing workers already include all 10,240 experts.
    # Apply the same 2 GiB transient margin to each independent extremum.
    out = {}
    for label in ('A1', 'B1', 'B2', 'A2'):
        audit = audits[label]
        res, workers = audit['resources'], audit['worker']
        need(isinstance(workers, list) and workers, 'missing worker memory evidence')
        swap = max(row['cg']['memory.swap.current'] for row in workers)
        peak = max(res['peak_bytes'], *(row['cg']['memory.current'] for row in workers))
        complement = label.startswith('A')
        extra = envelope._ARENA + (PREVIOUS_CONTROL_SLOTS - SLOTS) * _BLOB if complement else 0
        stock = dict(available_bytes=res['available_bytes'], peak_bytes=peak,
                     gpu_free_mib=res['gpu_free_mib'], swap_bytes=swap)
        out[label] = envelope._envelope(stock, extra)
    return out


def _binary_option(path):
    source = path.parents[2]/'repo/engine/src'
    need(down._digest(source/'core/pinned.cu') == _ALLOCATOR and
         down._digest(source/'program/generate.cpp') == _PROGRAM and down._digest(path) == down.PINS['helpfix'],
         'allocator, cache sizing source or installed executable differs')
    with path.open('rb') as binary, mmap.mmap(binary.fileno(), 0, access=mmap.ACCESS_READ) as image:
        need(all(image.find(marker) >= 0 for marker in
                 (b'--expert-cache', b'STRATA_NO_ARENA_THP', _THP.encode())),
             'installed executable lacks private loader option evidence')


def study(source):
    result, _arms, audits = stop.read(source, workers=True)
    need(result['evidence_sha256'] == stop.EVIDENCE and result['outcome'] == 'unsafe',
         'different historical evidence')
    # stop.read authenticates this exact plan and each worker image. Bind the
    # reread plan to that same digest before using its stock configuration.
    snapshot = stop._Snapshot(source, False)
    plan = snapshot.sealed('plan.json')
    need(guard.digest(plan) == stop.PLAN and plan['binary'] == down.PINS['helpfix'] and
         plan['inputs'][plan['cfg']['exe']]['sha'] == down.PINS['helpfix'],
         'different pinned executable or plan')
    _binary_option(Path(plan['cfg']['exe']))
    control, candidate = pair(plan['cfg'])
    slots = {label: audits[label]['native']['expert_slots'] for label in ('A1', 'B1', 'B2', 'A2')}
    need(slots == dict(A1=PREVIOUS_CONTROL_SLOTS, B1=SLOTS, B2=SLOTS, A2=PREVIOUS_CONTROL_SLOTS),
         'different historical auto capacities')
    need(all(audits[label]['native']['matched'] for label in slots), 'historical native audit mismatch')
    memory = _memory(audits)
    return dict(evidence_sha256=stop.EVIDENCE, executable_sha256=down.PINS['helpfix'],
                allocator_sha256=_ALLOCATOR, program_sha256=_PROGRAM, control_sha256=guard.digest(control),
                candidate_sha256=guard.digest(candidate),
                slots=SLOTS, reserve_mib=RESERVE_MIB, old_control_slots=PREVIOUS_CONTROL_SLOTS,
                slot_difference=PREVIOUS_CONTROL_SLOTS-SLOTS, historical_auto_slots=slots,
                memory=memory, thp_scope='arena advice request only; not a global THP disable',
                historical_outcome='unsafe', timed=False, deployment=False,
                screen=all(row['screen'] for row in memory.values()))
