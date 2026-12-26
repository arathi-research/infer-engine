"""Audit the solo MTP4 cost trial's native trace, not its performance.

The serve trace omits the first, single-output window. It records the executed
width (after graph fitting), source and post-stop-bound acceptance. Request
headers contain prompt length, not identity; the caller must bind request order,
the executable, arguments and environment independently. Native timing and all
token columns are transient and never become evidence.
"""
from collections import Counter
from hashlib import sha256
import re

from deep256_fixed_trace import EOS
from deep256_history import HEADER
from deep256_panel import CONTEXT, _count, need

_WRITERS = 6
_MTP_WIDTH = 4
# Narrow CUDA serve can raise the lookup cap to 12 with the default mask:
# MTP widths, MTP+1, MTP+2 and 12. A graph-fit fallback may still tag T1 as
# lookup. The wide build has no automatic raise and is a subset of this mask.
_LOOKUP_WIDTHS = frozenset((1, 2, 3, 4, 5, 6, 12))
_MAX_LOOKUP_DRAFTS = max(_LOOKUP_WIDTHS) - 1
_SOURCES = ('single', 'mtp', 'lookup')
_HEAD = re.compile(r'R ([0-9]{1,6}) ([0-9]{1,2}) ([0-9]{1,2}) ([01]) [0-9]+\.[0-9]{3} ([0-9]{1,2}) ([0-9]{1,2})')
_PROB = re.compile(r'(?:0\.[0-9]{4}|1\.0000)')
_TOKEN = re.compile(r'(?:0|[1-9][0-9]{0,9})')
_NAME = re.compile(r'[a-z][a-z0-9-]{0,63}')


def _receipts(rows):
    need(isinstance(rows, list) and len(rows) == _WRITERS + 2 and all(isinstance(row, dict) for row in rows),
         'expected warm, six writers and tool receipts')
    names = [row.get('name') for row in rows]
    need(all(isinstance(name, str) and _NAME.fullmatch(name) for name in names) and len(set(names)) == len(names)
         and names[0] == 'warm' and names[-1] in ('tool', 'tool0')
         and not {'tool', 'tool0', 'tool1'}.intersection(names[1:-1]), 'wrong trace receipt order')
    for i, row in enumerate(rows):
        cap = 32 if i == 0 else 192 if i == _WRITERS + 1 else 768
        n, out = _count(row, 'n', 1), _count(row, 'out', 2)
        native = row.get('native')
        cached = _count(native, 'cache_n')
        offered, accepted = _count(native, 'draft_n'), _count(native, 'draft_n_accepted')
        need(row.get('finish') == ('tool_calls' if i == _WRITERS + 1 else 'stop')
             and out <= cap and n + cap <= CONTEXT, 'invalid trace receipt finish or cap')
        need(_count(native, 'prompt_n') + cached == n and _count(row, 'cached') == cached
             and _count(native, 'predicted_n') == out and accepted <= min(offered, out - 2)
             and offered <= _MAX_LOOKUP_DRAFTS * (out - 1 - accepted), 'inconsistent trace receipt counts')


def _fields(field):
    if not field:
        return []
    need(field.startswith(' '), 'invalid trace column spacing')
    return field[1:].split(' ')


def _tokens(field, count):
    values = _fields(field)
    need(len(values) == count and all(_TOKEN.fullmatch(v) and
         (len(v) < 10 or v <= '2147483647') for v in values), 'invalid trace token column')
    return values


def _round(line, pos, remaining):
    need(isinstance(line, str) and len(line) <= 512 and line.endswith('\n'), 'missing or partial trace round')
    sections = line[:-1].split(' |')
    head = _HEAD.fullmatch(sections[0])
    need(len(sections) == 5 and head, 'invalid trace round')
    at, width, accepted, lookup, k, match = map(int, head.groups())
    need(at == pos, 'trace position drift')
    need(0 <= accepted < width and accepted < remaining and
         (width in _LOOKUP_WIDTHS if lookup else 1 <= width <= _MTP_WIDTH), 'invalid trace width or acceptance')
    need(k <= _MAX_LOOKUP_DRAFTS and (3 <= match <= min(64, pos) if k else match == 0),
         'invalid trace lookup proposal')
    probs = _fields(sections[1])
    need(len(probs) == 7 and all(_PROB.fullmatch(p) for p in probs), 'invalid trace probability column')
    mtp = _tokens(sections[2], 7)
    suffix = _tokens(sections[3], k)
    output = _tokens(sections[4], accepted + 1)
    if lookup:
        need(k >= max(1, width - 1) and suffix[0] == mtp[0], 'invalid selected lookup source')
        drafts = suffix
    else:
        # Four decimals can round probabilities from either side of .5 to .5000.
        need(all(p >= '0.5000' for p in probs[:width - 1]) and
             (width == _MTP_WIDTH or probs[width - 1] <= '0.5000'), 'trace width violates MTP confidence gate')
        drafts = mtp
    terminal = accepted + 1 == remaining
    need(not any(t in EOS for t in output[:-1]) and (output[-1] in EOS) == terminal, 'trace terminal boundary mismatch')
    need(all(drafts[i] == output[i] for i in range(accepted)) and
         (terminal or accepted == width - 1 or drafts[accepted] != output[-1]), 'trace draft acceptance mismatch')
    return width, ('lookup' if lookup else 'mtp' if width > 1 else 'single'), accepted


def _work():
    return dict(rounds=0, offered=0, accepted=0)


def _request(lines, row, writer):
    work, widths = _work(), Counter()
    sources = {source: _work() for source in _SOURCES}
    schedule, fingerprint = [], sha256()
    emitted = 1  # The untraced initial window contributes one output and no drafts.
    while emitted < row['out']:
        width, source, accepted = _round(next(lines, None), row['n'] + emitted - 1, row['out'] - emitted)
        emitted += accepted + 1
        work['rounds'] += 1
        work['offered'] += width - 1
        work['accepted'] += accepted
        if writer:
            schedule.append([width, source, accepted])
            fingerprint.update(bytes((width, source == 'lookup')))
            widths[str(width)] += 1
            counts = sources[source]
            counts['rounds'] += 1
            counts['offered'] += width - 1
            counts['accepted'] += accepted
    native = row['native']
    need((work['offered'], work['accepted']) == (native['draft_n'], native['draft_n_accepted']),
         'trace drafts disagree with native receipt')
    result = dict(name=row['name'], n=row['n'], out=emitted, **work)
    if writer:
        result.update(widths=dict(widths), sources=sources, schedule=schedule, fingerprint=fingerprint.hexdigest())
    return result


def reduce_trace(lines, rows):
    """Reduce warm + six writers through the complete tool header, ignoring its tail.

    Read after worker drain. The CUDA engine normally returns on QUIT/EOF and
    flushes the buffered stdio stream at exit; a signalled engine may not. A
    missing header or a partial writer cannot prove the schedule. The tool's
    successful receipt and complete header are only a delimiter, not a traced
    result, so no bytes after its header are needed or consumed. The aggregate
    counts cover writers only; ``single`` means a non-lookup one-row window.
    """
    _receipts(rows)
    lines = iter(lines)
    writers = []
    widths = Counter()
    sources = {source: _work() for source in _SOURCES}
    work = _work()
    for i, row in enumerate(rows):
        line = next(lines, None)
        need(isinstance(line, str) and len(line) <= 48 and line.isascii(), 'missing or invalid trace header')
        header = HEADER.fullmatch(line)
        need(header and int(header[1]) == row['n'], 'trace request header mismatch')
        if i == _WRITERS + 1:
            break
        result = _request(lines, row, i != 0)
        if not i:
            warm = result
            continue
        writers.append(result)
        widths.update(result['widths'])
        for field in work:
            work[field] += result[field]
            for source in sources:
                sources[source][field] += result['sources'][source][field]
    return dict(writers=writers, warm=warm, delimiter=dict(name=row['name'], n=row['n']),
                widths=dict(widths), sources=sources, **work)


def compare(control, candidate):
    """Count first changed choices on the shared, acceptance-aligned prefix.

    Compare width/source before acceptance in each round. After an acceptance
    split the next round starts at a different output position, so later
    differences cannot establish a changed choice on that shared prefix. A
    shorter but otherwise identical prefix is not a changed choice either.
    """
    left, right = control['writers'], candidate['writers']
    need(len(left) == len(right) == _WRITERS and
         [(w['name'], w['n']) for w in left] == [(w['name'], w['n']) for w in right], 'unpaired trace writers')
    writers = []
    changed = 0
    for a, b in zip(left, right):
        first, second = a['schedule'], b['schedule']
        evidence = dict(name=a['name'], compared_rounds=0, kind='same' if len(first) == len(second) else 'shorter_trace')
        offset = 0
        for i, ((tw, ts, ta), (cw, cs, ca)) in enumerate(zip(first, second), 1):
            evidence['compared_rounds'] = i
            if tw != cw or ts != cs:
                changed += 1
                evidence.update(kind='choice', offset=offset, control=[tw, ts], candidate=[cw, cs])
                break
            if ta != ca:
                evidence.update(kind='acceptance_split', offset=offset)
                break
            offset += ta + 1
        writers.append(evidence)
    return dict(changed_writers=changed, writers=writers)
