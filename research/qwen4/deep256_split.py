"""Epoch 24: inspect only the six MTP rounds leading to the known acceptance split."""
from deep256_history import HEADER, ROUND
from deep256_panel import need
from deep256_repeat import first_difference


def prefix(lines, probes, baseline):
    groups = []
    active = None
    for line in lines:
        if line.startswith('#'):
            header = HEADER.fullmatch(line)
            need(header, 'bad request delimiter')
            if len(groups)==2:
                break
            active = None
            if int(header[1]) == probes[0]['n']:
                active = []
                groups.append(active)
        elif active is not None and len(active)<6:
            active.append(decode(line))
    need(len(groups)==2 and all(len(g)==6 for g in groups), 'incomplete MTP prefixes')
    for got, old in zip(probes,baseline,strict=True):
        need(all(got[k]==old[k] for k in old if k not in ('wall_s','tps','schedule'))
             and [list(row) for row in got['schedule']]==old['schedule'], 'probe did not reproduce')
    return groups


def mtp_columns(line):
    m = ROUND.match(line)
    columns = line.split('|')
    need(m and m[4]=='0' and len(columns)==5, 'expected MTP round')
    width, accepted = int(m[2]), int(m[3])
    drafts = columns[2].split()[:width-1]
    outputs = columns[4].split()
    need(0 <= accepted < width and len(drafts)==width-1 and len(outputs)==accepted+1, 'invalid acceptance counts')
    need(drafts[:accepted]==outputs[:accepted], 'accepted prefix mismatch')
    return drafts, outputs, accepted < len(drafts) and drafts[accepted] == outputs[-1]


def decode(line):
    drafts, outputs, matched = mtp_columns(line)
    need(not matched, 'inconsistent acceptance')
    return drafts, outputs


def compare(left,right):
    result = {}
    for col,name in enumerate(('draft','verifier')):
        for i,(a,b) in enumerate(zip(left,right,strict=True),1):
            # A rejected draft shortens the output column. Absence isn't a token mismatch.
            shared = min(len(a[col]),len(b[col]))
            slot = first_difference(a[col][:shared],b[col][:shared])
            if slot:
                result[name] = dict(round=i,slot=slot)
                break
        else:
            result[name] = None
    return result


def decision(data):
    a,b,c = (data[n] for n in ('A1','B','A2'))
    need(a==c and a[0]==b[0], 'prefix controls disagree')
    return dict(late=compare(a[1],b[1]), original=compare(*a), reordered=compare(*b))
