"""Audit native decode-cache evidence; caller separately attests argv and environment.

The pool's lookups exclude PCIe-offloaded entries.  Report both components;
processor placement is inferred from the native policy, not measured per entry.
"""
import re

from deep256_campaign_exposure import _COUNT, _PROMPT
from deep256_panel import need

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
_SHARE_ON = re.compile(r'prefill: the CPU share is ON by default for prompt chunks up to ([0-9]{1,19}) tokens .*')


def _percentage(text, numerator, denominator):
    # Native prints one decimal; allow a half-unit for floating-point rounding.
    return abs(float(text) - 100.0 * numerator / denominator) <= 0.051


def _profile(lines, gpu_misses):
    def one(prefix, pattern):
        candidates = [line for line in lines if line.startswith(prefix)]
        need(len(candidates) == 1, 'missing or duplicate native profile evidence')
        match = pattern.fullmatch(candidates[0])
        need(match is not None, 'malformed native profile evidence')
        return match

    probe = one('strata generate: PCIe probe:', _PROBE)
    sizing = one('strata generate: expert cache auto:',
                 re.compile(r'strata generate: expert cache auto: .+ -> ([0-9]+) slots'))
    entries = [line for line in lines if line.startswith('strata generate: expert cache ') and line != sizing[0]]
    need(len(entries) == 1, 'missing or duplicate cache evidence')
    cache = _CACHE.fullmatch(entries[0])
    need(cache and cache[1] == sizing[1], 'mismatched auto cache capacity')
    share = one('prefill: CPU share rule:', _SHARE)
    share_on = one('prefill: the CPU share is ON by default', _SHARE_ON)
    link, fraction = map(float, probe.groups())
    share_link, nonresident, experts, workers, prefill_max, prefill_nt = share.groups()
    slots = int(cache[1])
    nonresident, experts, workers, prefill_max, prefill_nt = map(
        int, (nonresident, experts, workers, prefill_max, prefill_nt))
    need(link > 0 and 0 < fraction <= 1 and float(share_link) == link and
         0 < slots < experts and nonresident == experts - slots and workers == 13 and
         prefill_max > 0 and prefill_nt > 0 and int(share_on[1]) == prefill_max,
         'inconsistent native profile')
    need(lines.count('PROFILE, ranked by routing frequency, no eviction.') == 1,
         'missing or duplicate expert profile policy')
    values = dict(expert_slots=slots, experts=experts, pool_workers=workers,
                  probe_gbps=link, probe_fraction=fraction, prefill_max=prefill_max, prefill_nt=prefill_nt)
    pool = [line for line in lines if re.match(r'strata generate: .*expert-pool workers', line)]
    need(len(pool) == 1 and re.fullmatch(r'strata generate: 13 expert-pool workers(?: \+ the host thread)?', pool[0]) is not None,
         'missing or unexpected expert pool')
    defaults = [line for line in lines if line.startswith('strata generate: STRATA_VERIFY_DEVICE_HITS=')]
    policies = [line for line in lines if line.startswith('strata serve: STRATA_VERIFY_DEVICE_HITS=')]
    need(defaults == ([] if gpu_misses else [_DEFAULT]) and policies == ([] if gpu_misses else [_POLICY]),
         'missing, duplicate or contradictory hit policy')
    need(not any('trying a smaller expert cache' in line or 'smaller tries' in line or
                 (not gpu_misses and line.startswith('strata serve: PCIe share:')) or
                 '0-slot expert cache mode' in line or 'no VRAM is left for the expert cache' in line or
                 line.startswith('prefill: the CPU share is off for this run') or
                 'CPU prefill share is not armed by default' in line
                 for line in lines), 'cache or placement fallback')
    fractions = [fraction if gpu_misses else 0.]
    for line in lines:
        if line.startswith('strata serve: PCIe share:'):
            change = re.search(r'(?:start |-> pcie_frac )([0-9]+\.[0-9]+) ', line)
            need(change and 0 <= float(change[1]) <= 1, 'invalid PCIe refinement')
            fractions.append(float(change[1]))
    return dict(**values, fractions=fractions)


def observe(log, rows, *, gpu_misses, routes_per_row=None, writer_counters=None):
    """Reconcile 24 native counters, including when a requested split did no work.

    Only uncached, unmerged, full-routing verifier rows have a known fanout.
    The initial window and each accepted draft are already in the output count.
    """
    need(type(gpu_misses) is bool and isinstance(log, str) and isinstance(rows, list) and len(rows) == 24,
         'invalid placement inputs')
    lines = [' '.join(line.split()) for line in log.splitlines()]
    values = _profile(lines, gpu_misses)
    totals = dict(hits=0, lookups=0, misses=0, writers_with_misses=0,
                  pool_misses=0, offloaded=0)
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
            if position in (0, 23):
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
            match = _HITS.fullmatch(line)
            need(position >= 0 and not hit_seen and match is not None, 'malformed or duplicate decode cache evidence')
            pct, hit, look, off, off_pct, routed = match.groups()
            hit, look = int(hit), int(look)
            off = int(off) if off is not None else 0
            need(look > 0 and hit <= look and _percentage(pct, hit, look), 'inconsistent cache counts')
            if off:
                need(int(routed) == look + off and _percentage(off_pct, off, look + off),
                     'inconsistent PCIe counts')
            else:
                need(off_pct is None, 'invalid PCIe counts')
            need(gpu_misses or off == 0, 'PCIe entries contradict stock policy')
            if 0 < position < 23:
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
                if writer_counters is not None:
                    writer_counters.append(dict(hits=hit, misses=misses))
            hit_seen = True
    need(position == 23 and hit_seen, 'incomplete native request counters')
    return {**values, **totals}


def audit(log, rows, *, gpu_misses):
    """Live screening additionally requires cache pressure and actual exposure."""
    result = observe(log, rows, gpu_misses=gpu_misses)
    need(result['misses'] > 0, 'no nonresident writer routes')
    need(not gpu_misses or result['offloaded'] > 0,
         f"zero GPU offloads across {result['misses']} nonresident writer routes")
    return result
