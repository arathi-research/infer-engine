"""Replay load-time backing of initially unbacked residents on the public-49 trace.

The GPU/stock RAM maps, admissions, staging and publication stay fixed. Only
return payload is removed. No arm learns or retains new pairs during replay.
"""
from collections import Counter
from dataclasses import dataclass, field
import hashlib
from io import BytesIO
from pathlib import Path

import deep256_host_mirror as mirror
from deep256_panel import Invalid, need

BUDGET = 2 << 30
BLOB = mirror.BLOB


@dataclass
class _Events:
    selected: list[int] = field(default_factory=lambda: [0, 0, 0])
    returns: Counter = field(default_factory=Counter)
    cold: set[int] = field(default_factory=set)
    landings: int = 0
    forced: int = 0
    published_exchanges: int = 0


def _initial_usage(stream):
    stream.readline()  # INIT
    slots = stream.readline().split()[1:]
    ram = stream.readline().split()[1:]
    stream.readline()  # PIN; pinned unbacked residents are also eligible at load.
    usage = stream.readline().split()[1:]
    # The control validates finite, nonnegative binary32 usage; unsigned bit
    # order is numeric order after normalizing -0 to +0.
    return {pair: int(value) & 0x7fffffff
            for pair, (slot, backed, value) in enumerate(zip(slots, ram, usage, strict=True))
            if slot != b'-1' and backed == b'0'}


def _extract(raw):
    # Only called after the bytes and grammar are authenticated by public 103.
    stream = BytesIO(raw)
    usage = _initial_usage(stream)
    cold = set(usage)
    sections, pending_victims = [], []
    pending = applied = 0
    for line in stream:
        if line.startswith(b'REQUEST '):
            if int(line[8:]) in (0, 1, 17, 23):
                section = _Events()
                sections.append(section)
        elif line.startswith(b'SWAP '):
            _, _, victim, _, _, kind = line.split()
            kind = int(kind)
            section.selected[kind] += 1
            pending += kind != 0
            if kind == 2:
                victim = int(victim)
                # Charge bytes to the staging request, even when publication
                # occurs under the next request's forced drain.
                section.returns[victim] += 1
                if victim in cold:
                    section.cold.add(victim)
                pending_victims.append(victim)
        elif line.startswith(b'APPLY '):
            _, forced, _, count = line.split()
            need(int(count) == pending, 'unmatched backing publication')
            section.landings += 1
            section.forced += int(forced)
            section.published_exchanges += len(pending_victims)
            applied += pending
            cold.difference_update(pending_victims)
            pending_victims.clear()
            pending = 0
    return usage, sections, applied, pending


def _choices(usage, sections, count):
    # Initial usage alone ranks the primary arm. In a uniform map, it simply
    # takes the lowest eligible pair indices, not a learned coldness signal.
    ranked = sorted(usage, key=lambda pair: (usage[pair], pair))
    index = tuple(usage)  # SLOTS array order is ascending flattened pair index.
    cutoff = usage[ranked[count-1]] if count else None
    fewer = sum(value < cutoff for value in usage.values()) if count else 0
    ties = dict(unique_usage_values=len(set(usage.values())),
                cutoff_tie_candidates=sum(value == cutoff for value in usage.values()),
                cutoff_tie_selected=count-fewer)
    # Midpoints of equal buckets in the eligible index list (not slot order).
    spaced = {index[(2*i+1)*len(index)//(2*count)] for i in range(count)}
    # A single hindsight set maximizes pooled writer bytes at equal blob cost.
    # It is not a per-stratum optimum or a usable load-time policy.
    writer_returns = sections[1].returns + sections[2].returns
    oracle = sorted(usage, key=lambda pair: (-writer_returns[pair], pair))[:count]
    return dict(least_used=set(ranked[:count]), evenly_spaced=spaced,
                full_initial_backing=usage.keys(), pooled_writer_oracle=set(oracle)), ties


def _saved(returns, backed):
    return BLOB * sum(count for pair, count in returns.items() if pair in backed)


def _report(events, reference, choices):
    h2d = BLOB * sum(events.selected[1:])
    d2h = BLOB * events.selected[2]
    cold = BLOB * len(events.cold)
    stock = dict(h2d_bytes=h2d, d2h_bytes=d2h, total_bytes=h2d+d2h)
    need(stock == reference['stock'] and events.selected == reference['selected_by_kind'] and
         (events.landings, events.forced, cold) == (reference['landings'], reference['forced_landings'],
                                                   reference['initial_cold_victim_d2h_bytes']),
         'unmatched public 103 backing control')
    # Only initially unbacked residents may be added at load, even for full
    # initial backing. Unlike 103's preload diagnostic, this arm cannot keep
    # new entrants' backing and need not save every stock return transfer.
    removable = _saved(events.returns, choices['full_initial_backing'])
    arms = {}
    for name, backed in choices.items():
        saved = _saved(events.returns, backed)
        arms[name] = dict(h2d_bytes=h2d, d2h_bytes=d2h-saved, total_bytes=h2d+d2h-saved,
                          saved_d2h_bytes=saved,
                          cold_victim_d2h_bytes=cold-BLOB*sum(pair in backed for pair in events.cold),
                          removable_d2h_fraction=saved/removable if removable else None)
    previous = {name: {key: reference[name][key] for key in ('h2d_bytes', 'd2h_bytes', 'saved_d2h_bytes')}
                for name in ('fifo_2_gib', 'initial_immutable_backing')}
    return dict(stock=stock, arms=arms, public_103=previous, removable_d2h_bytes=removable,
                initial_cold_victim_d2h_bytes=cold, selected_by_kind=events.selected,
                landings=events.landings, forced_landings=events.forced,
                published_type2_exchanges=events.published_exchanges)


def _passes(row):
    arm = row['arms']['least_used']
    removable = row['removable_d2h_bytes']
    return (removable > 0 and 4*arm['saved_d2h_bytes'] >= 3*removable and
            arm['h2d_bytes'] == row['stock']['h2d_bytes'])


def _compare(raw, reference, timeline, initial_fill_bytes, budget=BUDGET):
    usage, sections, applied, pending = _extract(raw)
    need(len(sections) == len(reference) == 4 and len(usage)*BLOB == initial_fill_bytes and
         (applied, pending) == (timeline['applied_swaps'], timeline['pending_swaps']),
         'unmatched public 103 initial backing or publication timeline')
    count = min(len(usage), budget//BLOB)
    choices, ties = _choices(usage, sections, count)
    warm, a, b, tool = (_report(section, control, choices)
                        for section, control in zip(sections, reference, strict=True))
    return dict(timeline=timeline, warm=warm, strata=[dict(a, writers=16), dict(b, writers=6)],
                terminal_tool=tool, budget_bytes=budget, blob_bytes=BLOB,
                initial_unbacked_residents=len(usage), usage_ties=ties,
                load_backing_bytes={name: len(backed)*BLOB for name, backed in choices.items()},
                public_103_initial_fill_bytes=initial_fill_bytes,
                screen=_passes(a) and _passes(b), timed=False, deployment=False)


def study(source: Path) -> dict:
    control = mirror.study(source)
    # The control does not expose its buffer. Authenticate the separately read
    # bytes against the exact same pin before extracting the narrow projection.
    try:
        with (source/'comparison'/mirror.ARM/mirror.EVENTS).open('rb') as stream:
            raw = stream.read(mirror.MAX_EVENTS+1)
    except OSError:
        raise Invalid('unavailable victim-prior trace') from None
    digest = control['events_sha256']
    need(0 < len(raw) <= mirror.MAX_EVENTS and hashlib.sha256(raw).hexdigest() == digest,
         'changed victim-prior trace')
    reference = (control['warm'], *control['strata'], control['terminal_tool'])
    return dict(events_sha256=digest, **_compare(raw, reference, control['timeline'],
                                                control['diagnostic_preload']['host_fill_bytes']))
