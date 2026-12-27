"""Offline replay of native route-dump placement, not observed transfers.

Assumes a fixed fraction, all layers PCIe eligible, no adaptive balance/fetch,
peer, helper or foresight, and sufficient staging/pinning. A dump cannot prove
those assumptions. Tail-skipped entries remain skipped in every policy. MIN1
also requires a nonzero quantized fraction, as native pcie_ok does.

replay returns windows (40-layer cycles), layer_windows, layers (40), widths
and miss_histogram (decimal-string keys to counts), fraction_num, policies,
and exposure_deltas. Each policy has distinct and entries dictionaries with
cpu, resident, pcie and skipped totals. Policies are cpu_only, fraction, and
fraction_min1; exposure_deltas gives the planned PCIe distinct/entries added
by fraction over cpu_only and fraction_min1 over fraction. Counts are aggregate
only, and say nothing about actual transfers, execution, or performance.
"""
import math
import re

from deep256_panel import need

LAYERS, TOP_K = 40, 8
MAX_LAYER_WINDOWS = 4_000_000
MAX_LINE = 1200
_NUMBER = r'(0|[1-9][0-9]?)'
_LINE = re.compile(' '.join([_NUMBER] * 4) + r' \|((?: (?:0|[1-9][0-9]{0,2}):(?:0|[1-9][0-9]?):[012])+)\n')


def replay(lines, *, fraction=0.15):
    """Consume native ASCII text lines once; reject malformed or partial dumps."""
    need(type(fraction) in (int, float) and 0 <= fraction <= 1
         and math.isfinite(fraction), 'invalid route fraction')
    return _consume(lines, int(fraction * 256 + .5))


def _consume(lines, num, *, validate_prefix=False):
    """The terminal tool may have an incomplete cycle; never return counts for a prefix."""
    widths, histogram = {}, {}
    # Classify each expert once. MIN1 differs from the fraction rule only
    # where that rule rounds to zero, and then takes the last eligible miss.
    groups, entries = [0, 0, 0], [0, 0, 0]
    chosen = chosen_entries = extra = extra_entries = 0
    count, width = 0, None
    for line in lines:
        need(count < MAX_LAYER_WINDOWS, 'route dump exceeds limit')
        need(type(line) is str and len(line) <= MAX_LINE, 'invalid route line')
        match = _LINE.fullmatch(line)
        need(match is not None, 'invalid route line')
        layer, n_tok, nd, nmiss = map(int, match.group(1, 2, 3, 4))
        need(layer == count % LAYERS and 1 <= n_tok <= 12, 'invalid route cycle')
        if layer == 0:
            width = n_tok
            key = str(width)
            widths[key] = widths.get(key, 0) + 1
        need(n_tok == width, 'invalid route cycle')
        need(TOP_K <= nd <= TOP_K * n_tok and nmiss <= nd, 'invalid route counts')
        share = (nmiss * num) >> 8
        seen = set()
        misses = rows = skipped = 0
        for entry in match.group(5).split():
            expert, n, state = map(int, entry.split(':'))
            need(expert < 256 and expert not in seen and 1 <= n <= n_tok, 'invalid route entry')
            if state == 0:
                misses += 1
                if misses > nmiss - share:
                    chosen_entries += n
                elif num and not share and nmiss >= 2 and misses == nmiss:
                    extra += 1
                    extra_entries += n
            elif state == 2:
                # The first routed expert is rank zero and cannot be tail-skipped.
                need(seen, 'invalid first skipped route')
                skipped += n
            seen.add(expert)
            groups[state] += 1
            entries[state] += n
            rows += n
        need(len(seen) == nd and rows == TOP_K * n_tok and misses == nmiss and
             skipped <= (TOP_K - 1) * n_tok, 'invalid route counts')
        histogram[str(nmiss)] = histogram.get(str(nmiss), 0) + 1
        chosen += share
        count += 1
    if validate_prefix:
        need(count >= LAYERS and not entries[2], 'invalid tool route prefix')
        return
    need(count > 0 and count % LAYERS == 0, 'incomplete route dump')

    def allocation(totals, selected):
        return dict(cpu=totals[0] - selected, resident=totals[1], skipped=totals[2], pcie=selected)

    def policy(distinct, weighted):
        return dict(distinct=allocation(groups, distinct), entries=allocation(entries, weighted))

    return dict(windows=count // LAYERS, layer_windows=count, layers=LAYERS,
                widths=widths, miss_histogram=histogram, fraction_num=num,
                policies=dict(cpu_only=policy(0, 0), fraction=policy(chosen, chosen_entries),
                              fraction_min1=policy(chosen + extra, chosen_entries + extra_entries)),
                exposure_deltas=dict(fraction_vs_cpu_only=dict(distinct=chosen, entries=chosen_entries),
                                     fraction_min1_vs_fraction=dict(distinct=extra, entries=extra_entries)))
