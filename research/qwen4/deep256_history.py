"""Order-only comparison: hold inputs fixed, not the two measured replies."""
import re

import deep256_panel as p
from deep256_repeat import first_difference

ORDERS = {'A1': (1,2,3,4,5,6), 'B': (1,2,3,5,4,6), 'A2': (1,2,3,4,5,6)}
TARGET = 'first-writer-latency'
HEADER = re.compile(r'# request prompt (\d+) df2 0 spec 4\n')
ROUND = re.compile(r'R (\d+) (\d+) (\d+) ([01]) [0-9.]+ \d+ \d+ \|')


def match(call, reference, probe=False):
    fields = ('role','prompt','cap','n','cached')
    if not probe:
        fields += ('answer','out','end')
    p.need(call['cached'] == 240006 and all(call[k] == reference[k] for k in fields), 'history mismatch')


def schedules(lines, probes):
    """Keep position, width, accepted drafts and source. Never retain the token columns."""
    early, late = probes
    n = early['n']
    p.need(n == late['n'], 'probe length mismatch')
    groups = []
    current = None
    for line in lines:
        if line.startswith('#'):
            header = HEADER.fullmatch(line)
            p.need(header, 'invalid request boundary')
            if len(groups) == 2:
                p.need(int(header[1]) != n, 'unexpected extra probe')
                current = None
                break  # Only the unscored tail follows. Its last line can be buffered.
            if int(header[1]) == n:
                current = []
                groups.append(current)
            else:
                current = None
        elif current is not None:
            m = ROUND.match(line)
            p.need(m and line.endswith('\n'), 'incomplete round')
            pos, width, accepted, lookup = map(int, m.groups())
            p.need(0 <= accepted < width <= 12, 'invalid round')
            if current:
                last = current[-1]
                p.need(pos == last[0]+last[2]+1, 'noncontiguous rounds')
            current.append((pos,width,accepted,lookup))
    p.need(current is None and len(groups)==2, 'missing trace delimiter')
    for rounds, row in zip(groups, probes, strict=True):
        suffix = [r for r in rounds if r[3]]
        p.need(rounds and len(suffix) == row['suffix_windows'], 'suffix window count mismatch')
        for subset, prefix in ((rounds,''), (suffix,'suffix_')):
            p.need(sum(r[1]-1 for r in subset) == row[prefix+'offered'] and
                   sum(r[2] for r in subset) == row[prefix+'accepted'], 'trace acceptance mismatch')
    return groups


def contrast(left, right):
    a,b = left['schedule'], right['schedule']
    # Do not call a change in accepted draft count a different policy choice.
    index = first_difference([(r[0],r[1],r[3]) for r in a], [(r[0],r[1],r[3]) for r in b])
    def at(rounds):
        return rounds[index-1] if index and index <= len(rounds) else None
    return dict(same_reply=(left['answer'],left['end']) == (right['answer'],right['end']),
                first_round_difference=first_difference(a,b), first_choice_difference=index,
                left_round=at(a), right_round=at(b))


def decide(arms):
    left, trial, right = (arms[k] for k in ORDERS)
    early = [contrast(left[0], other[0]) for other in (trial,right)]
    controls = contrast(left[1],right[1])
    changed = contrast(left[1],trial[1])
    matched = controls['same_reply'] and all(c['same_reply'] for c in early)
    return dict(matched=matched, order_signal=matched and not changed['same_reply'],
                early=early, controls=controls, late=changed,
                within={name:contrast(*pair) for name,pair in arms.items()})
