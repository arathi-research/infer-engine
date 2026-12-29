"""Audit native decode-cache evidence; caller separately attests argv and environment.

The pool's lookups exclude PCIe-offloaded entries.  Report both components;
processor placement is inferred from the native policy, not measured per entry.
"""
import re

from deep256_campaign_exposure import _COUNT, _PROMPT, _WRITERS
from deep256_panel import need
from deep256_replay_routes import LAYERS, TOP_K

_HITS = re.compile(
    rf'strata serve: decode expert cache hit rate: ([0-9]+\.[0-9])% \({_COUNT} hits / {_COUNT} lookups\)'
    rf'(?:; {_COUNT} more read by the GPU over PCIe or from another GPU \(([0-9]+\.[0-9])% of all {_COUNT} routed\))?'
)
_POLICY = ('strata serve: STRATA_VERIFY_DEVICE_HITS=1: planning VRAM expert hits on-device '
           '(--pcie-frac 0: no plan/PCIe flag waits)')
_DEFAULT = ('strata generate: STRATA_VERIFY_DEVICE_HITS=1 -> pcie_frac 0.00 '
            '(on-device VRAM hit planning; pass --pcie-frac or STRATA_VERIFY_DEVICE_HITS=0 to override)')
_PROBE = re.compile(r'strata generate: PCIe probe: ([0-9]{1,19}\.[0-9]) GB/s host->device '
                    r'\(best of [0-9. ]+\) -> pcie_frac ([0-9]{1,19}\.[0-9]{1,19}) \(default [0-9]+\.[0-9]+\)')
_CACHE = re.compile(r'strata generate: expert cache ([0-9]{1,19}) slots, [0-9]+\.[0-9]+ GiB of VRAM; policy is')
_SHARE = re.compile(r"prefill: CPU share rule: the card's link reads ([0-9]{1,19}\.[0-9]) GB/s and "
                    r"([0-9]{1,19}) of ([0-9]{1,19}) experts are not on it \([0-9]+\.[0-9]+ GB, a stream floor of "
                    r"[0-9]+ ms\), ([0-9]{1,19}) pool workers: chunks up to ([0-9]{1,19}) tokens take the share, "
                    r"experts of up to ([0-9]{1,19}) tokens go to the CPU\. .*")
_SHARE_ON = re.compile(rf'prefill: the CPU share is ON by default for prompt chunks up to {_COUNT} tokens .*')
_AUTO = 'strata generate: expert cache auto:'
_AUTO_SLOTS = re.compile(rf'{_AUTO} .+ -> {_COUNT} slots')
_FIXED_AUTO_SLOTS = re.compile(
    rf'{_AUTO} [0-9]+\.[0-9]{{2}} GiB free, 2048 MiB reserved \(\+[0-9]+ MiB for the draft head'
    rf'(?:, \+[0-9]+ MiB for what is allocated after the cache)?\) -> {_COUNT} slots'
)
_FIXED_SHARE_ON = re.compile(
    rf'prefill: the CPU share is ON by default for prompt chunks up to {_COUNT} tokens '
    r'\(the idle CPU takes some of the experts the GPU would stream[^)]*\)\..*'
)
_PINNED = re.compile(
    r'FileExpertSource: mapped pinned cache complement ready: resident ([0-9]{1,19}\.[0-9]{2}) GiB, '
    r'pinned ([0-9]{1,19}\.[0-9]{2}) GiB in [0-9]+ s; page-locked and mapped'
)
_FIXED_FORBIDDEN = (
    'strata generate: PCIe probe', 'strata serve: PCIe share:', 'prefill: CPU share rule',
    'strata serve: layer split of two cards:', 'strata serve: every expert is in the GPU cache',
    'strata serve: STRATA_PREFILL_CPU_SHARE_BATCH=', 'strata: WARNING STRATA_PREFILL_CPU_SHARE=',
    'strata serve: STRATA_ROUTE_TAIL_SKIP=', 'strata serve: route tail skip:',
    'strata trace:', 'pool trace:', 'prefill alloc trace:', 'strata cold-trace:', 'strata parktrace:',
    'routing dumped ', 'strata generate: the routing trace saw ', 'compulsory-miss (', 'R4.2g PER-LAYER:',
    'strata generate: WARNING: the whole resident RAM mode does not fit',
    'strata generate: WARNING: the resident RAM mode does not fit',
    'strata generate: WARNING: the RAM budget (', 'strata generate: CPU expert residency:',
)


def _percentage(text, numerator, denominator):
    # Native prints one decimal; allow a half-unit for floating-point rounding.
    return abs(float(text) - 100.0 * numerator / denominator) <= 0.051


def _one(lines, prefix, pattern):
    candidates = [line for line in lines if line.startswith(prefix)]
    need(len(candidates) == 1, 'missing or duplicate native profile evidence')
    match = pattern.fullmatch(candidates[0])
    need(match is not None, 'malformed native profile evidence')
    return match


def _common_profile(lines, *, default_hits, fixed, prompt_cpu=True, explicit_slots=None):
    if explicit_slots is None:
        sizing = _one(lines, _AUTO, _FIXED_AUTO_SLOTS if fixed else _AUTO_SLOTS)
        expected = sizing[1]
        entries = [line for line in lines if line.startswith('strata generate: expert cache ') and line != sizing[0]]
    else:
        need(type(explicit_slots) is int and explicit_slots > 0 and not fixed and
             not any(line.startswith(_AUTO) or 'shrinking the expert cache' in line for line in lines),
             'unexpected cache sizing mode')
        expected = str(explicit_slots)
        entries = [line for line in lines if line.startswith('strata generate: expert cache ')]
    need(len(entries) == 1, 'missing or duplicate cache evidence')
    cache = _CACHE.fullmatch(entries[0])
    need(cache and cache[1] == expected, 'mismatched cache capacity')
    banner = 'prefill: the CPU share is ON by default'
    if prompt_cpu:
        share_on = _one(lines, banner, _FIXED_SHARE_ON if fixed else _SHARE_ON)
        prefill_max = int(share_on[1])
    else:
        need(not any(line.startswith((banner, 'prefill: CPU share rule:', 'strata: WARNING STRATA_PREFILL_CPU_SHARE='))
                     for line in lines), 'unexpected prompt CPU sharing')
        prefill_max = 0
    need(lines.count('PROFILE, ranked by routing frequency, no eviction.') == 1,
         'missing or duplicate expert profile policy')
    pool = [line for line in lines if re.match(r'strata generate: .*expert-pool workers', line)]
    need(len(pool) == 1 and re.fullmatch(r'strata generate: 13 expert-pool workers(?: \+ the host thread)?', pool[0]) is not None,
         'missing or unexpected expert pool')
    defaults = [line for line in lines if line.startswith('strata generate: STRATA_VERIFY_DEVICE_HITS=')]
    policies = [line for line in lines if line.startswith('strata serve: STRATA_VERIFY_DEVICE_HITS=')]
    need(defaults == ([_DEFAULT] if default_hits else []) and policies == ([_POLICY] if default_hits else []),
         'missing, duplicate or contradictory hit policy')
    need(not any('trying a smaller expert cache' in line or 'smaller tries' in line or
                 (default_hits and line.startswith('strata serve: PCIe share:')) or
                 '0-slot expert cache mode' in line or 'no VRAM is left for the expert cache' in line or
                 line.startswith('prefill: the CPU share is off for this run') or
                 'CPU prefill share is not armed by default' in line
                 for line in lines), 'cache or placement fallback')
    return dict(expert_slots=int(cache[1]), pool_workers=13, prefill_max=prefill_max)


def _profile(lines, gpu_misses, *, prompt_cpu=True, explicit_slots=None):
    values = _common_profile(lines, default_hits=not gpu_misses, fixed=False, prompt_cpu=prompt_cpu,
                             explicit_slots=explicit_slots)
    probe = _one(lines, 'strata generate: PCIe probe:', _PROBE)
    link, fraction = map(float, probe.groups())
    if not prompt_cpu:
        # Without the CPU share the automatic limits banner is absent.
        # Geometry comes from the pinned pack; the native witness counts actual work.
        need(not gpu_misses and 0 < values['expert_slots'] < LAYERS*256 and link > 0 and 0 < fraction <= 1,
             'invalid disabled-share profile')
        return dict(**values, experts=LAYERS*256, prefill_nt=0, probe_gbps=link,
                    probe_fraction=fraction, fractions=[0.])
    share = _one(lines, 'prefill: CPU share rule:', _SHARE)
    share_link, nonresident, experts, workers, prefill_max, prefill_nt = share.groups()
    slots = values['expert_slots']
    nonresident, experts, workers, prefill_max, prefill_nt = map(
        int, (nonresident, experts, workers, prefill_max, prefill_nt))
    need(link > 0 and 0 < fraction <= 1 and float(share_link) == link and
         0 < slots < experts and nonresident == experts - slots and workers == values['pool_workers'] and
         prefill_max > 0 and prefill_nt > 0 and values['prefill_max'] == prefill_max,
         'inconsistent native profile')
    fractions = [fraction if gpu_misses else 0.]
    for line in lines:
        if line.startswith('strata serve: PCIe share:'):
            change = re.search(r'(?:start |-> pcie_frac )([0-9]+\.[0-9]+) ', line)
            need(change and 0 <= float(change[1]) <= 1, 'invalid PCIe refinement')
            fractions.append(float(change[1]))
    return dict(**values, experts=experts, prefill_nt=prefill_nt, probe_gbps=link,
                probe_fraction=fraction, fractions=fractions)


def _fixed_profile(lines):
    need(not any(line.startswith(_FIXED_FORBIDDEN) or 'shrinking the expert cache' in line or
                 (line.startswith('strata serve: draft costs:') and 'PCIe share' in line)
                 for line in lines), 'contradictory fixed placement evidence')
    values = _common_profile(lines, default_hits=False, fixed=True)
    complement = [line for line in lines if line.startswith('FileExpertSource: ') and
                  ' cache complement ready' in line]
    pinned = _PINNED.fullmatch(complement[0]) if len(complement) == 1 else None
    need(pinned and pinned[1] == pinned[2] and float(pinned[1]) > 0,
         'missing, duplicate or unexpected mapped pinned cache complement')
    need(0 < values['expert_slots'] < LAYERS * 256 and values['prefill_max'] == 3072,
         'inconsistent fixed native profile')
    # Model geometry and the unprobed CPU share width are not log counters.
    return dict(**values, experts=LAYERS * 256, prefill_nt=8)


def _lines(log, rows):
    need(isinstance(log, str) and isinstance(rows, list) and len(rows) == _WRITERS + 2,
         'invalid placement inputs')
    return [' '.join(line.split()) for line in log.splitlines()]


def decode_counts(line):
    """Check both native denominators before using any request-level count."""
    match = _HITS.fullmatch(line)
    need(match is not None, 'malformed decode cache evidence')
    pct, hit, look, off, off_pct, routed = match.groups()
    hit, look = int(hit), int(look)
    off = int(off) if off is not None else 0
    need(look > 0 and hit <= look and _percentage(pct, hit, look), 'inconsistent cache counts')
    if off:
        need(int(routed) == look + off and _percentage(off_pct, off, look + off),
             'inconsistent PCIe counts')
    else:
        need(off_pct is None, 'invalid PCIe counts')
    return hit, look, off


def _counters(lines, rows, *, gpu_misses, routes_per_row, writer_counters=None, count_offloaded_writers=False):
    totals = dict(hits=0, lookups=0, misses=0, writers_with_misses=0, pool_misses=0, offloaded=0)
    if count_offloaded_writers:
        totals['writers_offloaded'] = 0
    last = _WRITERS + 1
    names = {'warm', 'tool'}
    position = -1
    hit_seen = False
    for line in lines:
        if re.match(r'strata serve: prompt\b(?! (?:chunk|room)\b)', line):
            match = _PROMPT.fullmatch(line)
            need(match is not None and (position == -1 or hit_seen), 'malformed or missing request summary')
            position += 1
            need(position < len(rows), 'extra request summary')
            row = rows[position]
            need(isinstance(row, dict), 'invalid request row')
            name = row.get('name')
            if position in (0, last):
                need(name == ('warm' if position == 0 else 'tool'), 'wrong request order')
            else:
                need(isinstance(name, str) and bool(name) and name not in names, 'invalid writer roster')
                names.add(name)
            prompt, reused, fresh, out, accepted, offered = map(int, match.groups())
            native = row.get('native')
            need(prompt == fresh > 0 and reused == 0 and out > 0 and accepted <= min(offered, out) and
                 isinstance(native, dict), 'invalid request counts')
            need(all(type(obj.get(key)) is int and obj[key] == expected for obj, key, expected in
                     ((row, 'n', prompt), (row, 'cached', reused), (row, 'out', out),
                      (native, 'prompt_n', fresh), (native, 'cache_n', reused), (native, 'predicted_n', out))),
                 'request count mismatch')
            hit_seen = False
        elif line.startswith('strata serve: decode expert cache hit rate'):
            need(position >= 0 and not hit_seen, 'orphan or duplicate decode cache evidence')
            hit, look, off = decode_counts(line)
            need(gpu_misses or off == 0, 'PCIe entries contradict stock policy')
            if 0 < position < last:
                if routes_per_row is not None:
                    need(look + off == (out + offered - accepted) * routes_per_row,
                         'writer route count disagrees with verified rows')
                misses = look - hit + off
                totals['hits'] += hit
                totals['lookups'] += look
                totals['pool_misses'] += look - hit
                totals['offloaded'] += off
                totals['misses'] += misses
                totals['writers_with_misses'] += misses > 0
                if count_offloaded_writers and off:
                    totals['writers_offloaded'] += 1
                if writer_counters is not None:
                    writer_counters.append(dict(hits=hit, misses=misses))
            hit_seen = True
    need(position == last and hit_seen, 'incomplete native request counters')
    return totals


def observe(log, rows, *, gpu_misses, routes_per_row=None, writer_counters=None):
    """Reconcile native counters even when a requested split did no work.

    Only uncached, unmerged, full-routing verifier rows have a known fanout.
    The initial window and each accepted draft are already in the output count.
    """
    need(type(gpu_misses) is bool, 'invalid placement inputs')
    lines = _lines(log, rows)
    return {**_profile(lines, gpu_misses),
            **_counters(lines, rows, gpu_misses=gpu_misses, routes_per_row=routes_per_row,
                        writer_counters=writer_counters)}


def observe_fixed(log, rows):
    """Both fixed-share arms allow GPU reads. Count the writers that actually saw them."""
    lines = _lines(log, rows)
    return {**_fixed_profile(lines),
            **_counters(lines, rows, gpu_misses=True, routes_per_row=LAYERS * TOP_K, count_offloaded_writers=True)}


def audit(log, rows, *, gpu_misses):
    """Live screening additionally requires cache pressure and actual exposure."""
    result = observe(log, rows, gpu_misses=gpu_misses)
    need(result['misses'] > 0, 'no nonresident writer routes')
    need(not gpu_misses or result['offloaded'] > 0,
         f"zero GPU offloads across {result['misses']} nonresident writer routes")
    return result
