"""Explain a rejected static control using observed flags, never invented cache contents."""
import argparse
import json
from pathlib import Path
import sys

import deep256_coding_routes as routes
from deep256_panel import Invalid, need
import deep256_residency_replay as static
import deep256_route_boundaries as boundaries
from deep256_static_residency import EXPERTS, PAIRS, SLOTS


class _History:
    """One observation per distinct dispatch. An unseen pair has no prior status."""
    def __init__(self, order):
        self.initial = bytearray(PAIRS)
        for i in range(SLOTS):
            self.initial[order[i]] = 1
        self.last = bytearray(PAIRS)
        self.owner = bytearray(PAIRS)  # 0 = unseen, otherwise 1-based writer
        self.both = bytearray(PAIRS)
        self.first_disagreement = None
        self.first_change = None
        self.writers = []

    def writer(self, stream, receipt):
        ordinal = len(self.writers) + 1
        dispatches = entries = missed = missed_rows = 0
        hot_miss = cold_hit = within = across = 0
        active = False
        active_groups = 0

        def observe(layer, expert, rows, hit, first):
            nonlocal dispatches, entries, missed, missed_rows, active, active_groups
            nonlocal hot_miss, cold_hit, within, across
            if first:
                active = False
            dispatches += 1
            entries += rows
            if not hit:
                missed += 1
                missed_rows += rows
                if not active:
                    active_groups += 1
                    active = True
            pair = layer * EXPERTS + expert
            if hit != self.initial[pair]:
                hot_miss += 1 - hit
                cold_hit += hit
                if self.first_disagreement is None:
                    self.first_disagreement = dict(writer=ordinal, dispatch=dispatches, observed=hit)
            previous = self.owner[pair]
            if previous and hit != self.last[pair]:
                if previous == ordinal:
                    within += 1
                else:
                    across += 1
                self.both[pair] = 1
                if self.first_change is None:
                    self.first_change = dict(writer=ordinal, dispatch=dispatches,
                                             previous_writer=previous, observed=hit)
            self.owner[pair] = ordinal
            self.last[pair] = hit

        windows, width = boundaries._shape(receipt)
        replay = boundaries._region(stream, windows, (1,), on_entry=observe)
        row = dict(dispatches=dispatches, entries=entries, missed=missed, missed_rows=missed_rows,
                   groups=replay['layer_windows'], active_groups=active_groups,
                   initial_hot_miss=hot_miss, initial_cold_hit=cold_hit, within=within, across=across)
        _reconcile(row, replay, width)
        self.writers.append(row)

    def summary(self, replay):
        totals = {k: sum(row[k] for row in self.writers) for k in self.writers[0]}
        _reconcile(totals, replay)
        need(self.first_disagreement is not None, 'no static rejection to explain')
        return dict(totals=totals, writers=self.writers, observed_pairs=PAIRS - self.owner.count(0),
                    pairs_in_both_states=self.both.count(1), first_disagreement=self.first_disagreement,
                    first_change=self.first_change, screen=False, bounds_available=False, deployment=False)


def _reconcile(row, replay, width=None):
    cpu = replay['policies']['cpu_only']
    groups = replay['layer_windows']
    if width is not None:
        need(width == sum(int(k)*v for k, v in replay['widths'].items()), 'writer width mismatch')
    need(row['dispatches'] == sum(cpu['distinct'].values()) and row['entries'] == sum(cpu['entries'].values()) and
         row['missed'] == cpu['distinct']['cpu'] and row['missed_rows'] == cpu['entries']['cpu'] and
         row['groups'] == groups and row['active_groups'] == groups - replay['miss_histogram'].get('0', 0),
         'unmatched native control')


def explain(capture, profile):
    order = static._control(profile)
    prefix = static._Slice(static._masks(order))
    history = _History(order)
    with routes.source(capture) as (stream, saved, original):
        stream.seek(0)
        startup = boundaries._STARTUP
        prompt = boundaries._warm_prompt(saved['warm'])
        for shape in (startup, prompt):
            boundaries._region(stream, len(shape), shape, on_entry=prefix.record)
        boundaries._region(stream, boundaries._shape(saved['warm'])[0], (1,), on_entry=prefix.record)
        region = original['writer_range']
        need(stream.tell() == region['start'] and len(saved['cases']) == 22, 'wrong writer start or count')
        for i, row in enumerate(saved['cases']):
            history.writer(stream, row)
            boundaries._cut(stream, saved['route_offsets'][i + 2])
        need(stream.tell() == region['end'], 'wrong writer end')
        report = history.summary(original['replay'])
    report.update(prefix_matches=prefix.flags, native_sha256=routes.NATIVE, writer_sha256=region['sha256'],
                  profile_sha256=routes.PROFILE, slots=SLOTS)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('profile', type=Path)
    args = parser.parse_args()
    try:
        report = explain(args.capture.absolute(), args.profile)
        print(json.dumps(report, sort_keys=True, separators=(',', ':'), allow_nan=False))
    except (Invalid, OSError, ValueError, RuntimeError, LookupError, TypeError, AttributeError, OverflowError):
        print('Profile diagnosis rejected: invalid or unavailable evidence.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
