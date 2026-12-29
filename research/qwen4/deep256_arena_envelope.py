"""Bound the host cost of a full native expert arena from two released stock starts."""
import json
from pathlib import Path
import re

from deep256_campaign_placement import _PINNED, _one
from deep256_host_mirror import BLOB, PAIRS
from deep256_isolation import handoff
from deep256_panel import need
from deep256_revision_diagnostic import diagnostic

_JOURNAL = '1ea6009a8bbb95acaee9606d1e4a84464c828b26eac5160822a6cc09ea59f0c0'
_PLAN = '956af702649c6963bffbf0462d283847f7fed4483afa8d4cad8c5293a4d13bc0'
_EVIDENCE = 'dff50496e5a39a90648daa2f6b06ea26c26af8a7f81c3d28f95b50f3b45c6244'
# These are the individual inputs reread after diagnostic authenticates the whole bracket.
_STARTS = {
    'S1': ('6dc8fc6467c54553bf86ae144f2e189b9893caa76cb2d543f8f2260a95298ab1',
           'e1a341990fd1f939b083b4d968d5e7c2f967ea832df843fbc2c6c086f44177e7'),
    'S2': ('5df7c1d41d4158757ea45133b6f9203057c7801b65c3941b6051d4eef9822eaa',
           'ff3d06d063356f118021ad5f896b0bcc532b9e11401ca9e358400b48c567b41f'),
}
_MIB, _GIB = 1 << 20, 1 << 30
_TRANSIENT = 2 * _GIB
_LIMITS = dict(min_available_bytes=8 * _GIB, max_worker_bytes=53 * _GIB, min_gpu_free_mib=1536)
_ARENA = PAIRS * BLOB


def _bounds(text, unit):
    """Outward integer bounds for a native printf value rounded to nearest."""
    whole, _, digits = text.partition('.')
    point, divisor = int(whole + digits), 2 * 10**len(digits)
    lo, hi = (2 * point - 1) * unit, (2 * point + 1) * unit
    return max(0, lo // divisor), (hi + divisor - 1) // divisor


def _loader(text, slots):
    lines = [' '.join(line.split()) for line in text.splitlines()]

    def one(prefix, suffix='', *, contains=None):
        candidates = lines if contains is None else [line for line in lines if contains in line]
        return _one(candidates, prefix, re.compile(re.escape(prefix) + suffix))

    pack = one('strata generate: native pack: ',
               r'.+ experts \(largest blob ([0-9]+\.[0-9]{2}) MB\), token embedding Q5_K '
               r'in mapped host memory \(([0-9]+) MiB, [0-9]+\.[0-9] s\)')
    one('strata generate: experts via mmap (--mmap-experts; the GGUF shards in place, no experts.bin)')
    ple = one('strata: the PLE table (', r'([0-9]+\.[0-9]) GiB\) was not locked in RAM: .+')
    one('strata generate: PLE table loaded ', r'\(not locked\) \(--ple-io ram\) in [0-9]+\.[0-9] s')
    allocation = one('FileExpertSource: allocating ', r'([0-9]+\.[0-9]{2}) GiB page-locked cache complement')
    ready = _one(lines, 'FileExpertSource: mapped pinned cache complement ready:', _PINNED)
    lend = one('FileExpertSource: ',
               r"([0-9]+) of the prompt path's ([0-9]+) lendable slots keep their experts in RAM too"
               r'(?: \(the others are read from the file when lent: not enough RAM for them\))?',
               contains='lendable slots keep their experts in RAM')
    resident = one('strata generate: resident RAM mode: ',
                   r'([0-9]+\.[0-9]{2}) GiB of experts in RAM \(page-locked\), ([0-9]+) in the GPU '
                   r'cache; adaptive swaps exchange them with the GPU cache \(no file reads\)')
    vram = one('strata serve: ', r'([0-9]+) MiB of VRAM free with everything loaded',
               contains='of VRAM free with everything loaded')
    kept, offered = map(int, lend.groups())
    need(0 <= kept <= offered <= slots < PAIRS and int(resident[2]) == slots, 'inconsistent native slot coverage')
    # The complement includes all non-GPU experts AND the GPU experts kept for lending.
    covered = PAIRS - slots + kept
    locked = covered * BLOB
    complement_bounds = _bounds(allocation[1], _GIB)
    need(all(value == allocation[1] for value in (ready[1], ready[2], resident[1])) and
         complement_bounds[0] <= locked <= complement_bounds[1], 'inconsistent page-locked complement bytes')
    blob_lo, blob_hi = _bounds(pack[1], 1_000_000)  # The pack banner uses decimal MB, not MiB.
    need(blob_lo <= BLOB <= blob_hi, 'different native expert payload')
    return dict(gpu_slots=slots, lend_slots_kept=kept, covered_pairs=covered,
                complement_locked_bytes=locked, complement_reported_bounds_bytes=complement_bounds,
                startup_gpu_free_mib=int(vram[1]), experts_file_mapped=True,
                embedding_file_bounds_bytes=_bounds(pack[2], _MIB),
                ple_file_bounds_bytes=_bounds(ple[1], _GIB), ple_locked=False)


def _verified(evidence, label, name, sha256):
    path = f'comparison/{label}/{name}'
    raw = evidence.read(path, mode=0o600)
    need(evidence.files[path] == sha256, 'changed arena start evidence')
    return raw


def _envelope(stock, retained_bytes):
    # Apply the same cost to independently observed extrema, not paired samples.
    added = retained_bytes + _TRANSIENT
    available = stock['available_bytes'] - added
    worker = stock['peak_bytes'] + added
    gpu = stock['gpu_free_mib']
    swap = stock['swap_bytes']
    return dict(extra_retained_bytes=retained_bytes, added_with_transient_bytes=added,
                available_lower_bytes=available, worker_upper_bytes=worker, gpu_free_mib=gpu,
                stock_swap_bytes=swap, screen=(available >= _LIMITS['min_available_bytes'] and
                                               worker <= _LIMITS['max_worker_bytes'] and
                                               gpu >= _LIMITS['min_gpu_free_mib'] and swap == 0))


def _start(loader, resources, workers):
    # The safety receipt uses the resource sampler peak. The independent worker
    # journal is also authenticated and can see a higher charge between ticks.
    worker_peak = swap = 0
    for row in workers:
        cg = row['cg']
        worker_peak = max(worker_peak, cg['memory.current'])
        swap = max(swap, cg['memory.swap.current'])
    stock = dict(available_bytes=resources['available_bytes'],
                 gpu_free_mib=min(resources['gpu_free_mib'], loader['startup_gpu_free_mib']),
                 resource_gpu_free_mib=resources['gpu_free_mib'], resource_peak_bytes=resources['peak_bytes'],
                 worker_journal_peak_bytes=worker_peak, peak_bytes=max(worker_peak, resources['peak_bytes']),
                 swap_bytes=swap)
    # Incremental assumes replacing the stock complement, never taking credit
    # for the reclaimable file mappings. No-credit assumes no memory is replaced.
    incremental = _envelope(stock, _ARENA - loader['complement_locked_bytes'])
    no_credit = _envelope(stock, _ARENA)
    return dict(loader=loader, stock=stock, incremental=incremental, no_credit=no_credit,
                screen=incremental['screen'] and no_credit['screen'])


def study(source: Path) -> dict:
    proof = diagnostic(source, journal_sha256=_JOURNAL, plan_sha256=_PLAN)
    need(proof['evidence_sha256'] == _EVIDENCE and tuple(proof['evidence']) == tuple(_STARTS),
         'different restored revision bracket')
    evidence = handoff._Evidence(source)
    starts = {}
    for label, (log_sha, worker_sha) in _STARTS.items():
        arm = proof['evidence'][label]
        text = _verified(evidence, label, 'engine.log', log_sha).decode()
        worker_log = _verified(evidence, label, 'worker.jsonl', worker_sha)
        starts[label] = _start(_loader(text, arm['native']['expert_slots']), arm['resources'],
                               (json.loads(row) for row in worker_log.splitlines()))
    return dict(evidence_sha256=_EVIDENCE, pairs=PAIRS, expert_bytes=BLOB, arena_bytes=_ARENA,
                transient_bytes=_TRANSIENT, limits=_LIMITS.copy(), starts=starts,
                stock_host_paging=proof['paging'],
                screen=all(start['screen'] for start in starts.values()), timed=False, deployment=False)
