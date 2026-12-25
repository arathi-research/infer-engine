"""Warm adaptive writer replay. Token-bearing trace columns stay transient."""
from collections import Counter
from itertools import combinations
from statistics import median

import deep256_history as history
import deep256_panel as p
import deep256_prefix_audit as audit
import deep256_prefix_repairs as workload
import deep256_prefix_tail as tail
import deep256_repeat as repeat
import deep256_split as split

N = 8
PROMPT = '147aef83f13fbb7ee37192198488714a5072fd7b46d342f422ad635d4b0a27f2'


# Native Qwen4 --eos-ids defaults in the pinned stock generate.cpp.
EOS = ('248044', '248046')


def groups(lines, calls, *, diagnostics=None):
    groups = []
    active = False
    terminal = False
    for line in lines:
        if line.startswith('#'):
            header = history.HEADER.fullmatch(line)
            p.need(header, 'invalid trace header')
            if active and diagnostics is not None:
                p.need(emitted == call['out'], 'trace completion count mismatch')
                if terminal:
                    diagnostics.append(dict(**meta, reason='bounded EOS'))
            if len(groups) == len(calls):
                break
            active = int(header[1]) == calls[0]['n']
            if active:
                call = calls[len(groups)]
                groups.append([])
                # Native trace skips the initial prompt window, which emits one token.
                emitted = 1
                terminal = False
        elif groups and active:
            match = history.ROUND.match(line)
            p.need(match and line.endswith('\n'), 'invalid trace round')
            pos, width, accepted, lookup = map(int, match.groups())
            if diagnostics is not None:
                if terminal:
                    diagnostics.append(dict(**meta, reason='round after matched EOS'))
                    p.need(False, 'round after matched EOS')
                meta = dict(request=len(groups), round=len(groups[-1])+1, position=pos,
                            width=width, accepted=accepted)
                if pos != call['n'] + emitted - 1:
                    diagnostics.append(dict(**meta, reason='position drift'))
                    p.need(False, 'trace position drift')
            if lookup:
                cols = line.split('|')
                drafts, outputs = cols[3].split(), cols[4].split()
                p.need(drafts and len(outputs) == accepted+1, 'incomplete lookup')
                drafts = (drafts + [drafts[-1]] * max(0, width-1-len(drafts)))[:width-1]
                p.need(drafts[:accepted] == outputs[:accepted], 'lookup mismatch')
            elif diagnostics is None:
                drafts, outputs = split.decode(line)
            else:
                try:
                    drafts, outputs, matched = split.mtp_columns(line)
                except p.Invalid as exc:
                    diagnostics.append(dict(**meta, reason=str(exc)))
                    raise
                if matched:
                    # serve_stop_bound clips committed rows through EOS, not past it.
                    terminal = (outputs[-1] in EOS and not any(t in EOS for t in outputs[:-1])
                                and call['end'] == 'stop' and emitted + len(outputs) == call['out'])
                    if not terminal:
                        diagnostics.append(dict(**meta, reason='unexplained matching draft',
                                                eos=outputs[-1] in EOS, finish=call['end'],
                                                remaining=call['out']-emitted-len(outputs)))
                        p.need(False, 'unexplained matching draft')
            emitted += len(outputs)
            groups[-1].append(((pos, width, lookup), drafts, outputs))
    else:
        p.need(False, 'missing trace delimiter')
    p.need(len(groups) == len(calls) and all(groups), 'incomplete replay')
    return groups


def first(a, b):
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x[0] != y[0]:
            return dict(kind='window', round=i)
        for col, kind in ((1, 'draft'), (2, 'verifier')):
            n = min(len(x[col]), len(y[col]))
            slot = repeat.first_difference(x[col][:n], y[col][:n])
            if slot:
                return dict(kind=kind, round=i, slot=slot)
        if len(x[2]) != len(y[2]):
            return dict(kind='acceptance', round=i)
    return dict(kind='length' if len(a) != len(b) else 'same')


def play(chat, fixtures):
    extra = audit.suites()[1]
    tasks = [f.task for f in extra.values()]
    request = workload.requests(chat, fixtures, tasks, pin=True)
    calls = []
    for i in range(N+1):
        text, call = request('writer', tasks[0].prompt, workload._CAP)
        p.need(call['prompt'] == PROMPT and call['n'] == 3322 and call['cached'] == (2677 if i else 0),
               'fixed writer drift')
        call['ok'] = audit.check(extra['dock_windows'], text)['ok']
        calls.append(call)
        # Also flush the buffered tail of the last target trace before shutdown.
        _, other = request('writer', tasks[1].prompt, workload._CAP)
        p.need(other['n'] != call['n'] and other['cached'] == 2677, 'separator drift')
    return calls


def reduce_trace(stream, calls, *, diagnostics=None):
    traces = groups(stream, calls, diagnostics=diagnostics)[1:]
    warm = calls[1:]
    pairs = []
    for i, j in combinations(range(N), 2):
        if warm[i]['answer'] != warm[j]['answer']:
            pairs.append(dict(left=i+1, right=j+1, grade_flip=warm[i]['ok'] != warm[j]['ok'],
                              **first(traces[i], traces[j])))
    return dict(calls=warm, differences=pairs, lookup=sum(r[0][2] for g in traces for r in g),
                distinct=len({c['answer'] for c in warm}), passed=sum(c['ok'] for c in warm),
                median_s=median(c['seconds'] for c in warm), first=dict(Counter(r['kind'] for r in pairs)))


def measure(run, work, name, plan, fixtures, deadline):
    import deep256_host as h
    import deep256_traces as traces
    import run_deep256 as runner
    from run_deep256_repairs import budget
    budget(deadline)
    arm = work/name
    arm.mkdir()
    trace = arm/'spec.tmp'
    cfg = runner.changed(plan['cfg'], 'STRATA_SPEC_TRACE', str(trace))
    slots = plan.get('expert_slots')
    if slots:
        cfg = runner.changed(cfg, 'expert-cache', str(slots))
    if name == 'B':
        cfg = runner.changed(cfg, 'suffix-draft', '0')
    h.save(arm/'config.json', dict(cfg=cfg, fixtures=fixtures.digest))
    h.coord.set_gpu_state('running', name, run.name, 'deep256')
    h.record(run, 'launch', arm=name)
    try:
        with h.private_trial(arm, cfg, plan['binary']) as (mon, key, startup):
            h.save(arm/'warmup.json', dict(startup_s=startup, warmup_s=runner.warm(mon, key)))

            def chat(body):
                budget(deadline)
                h.need(mon.paging.peak == 0, 'observed paging')
                row = mon.chat(key, tail.reserve_tail(body))
                runner.append_sample(arm, row)
                return row

            calls = play(chat, fixtures)
            budget(deadline)
        h.need(traces.released(arm) and mon.paging.peak == 0, 'unsafe release')
        if slots:
            with (arm/'engine.log').open(errors='replace') as log:
                h.need(any(f'expert cache {slots} slots,' in line for line in log), 'expert capacity drift')
        diagnostics = [] if plan.get('terminal_eos') else None
        try:
            with trace.open() as stream:
                result = reduce_trace(stream, calls, diagnostics=diagnostics)
        finally:
            if diagnostics is not None:
                h.save(arm/'acceptance.json', diagnostics)
    finally:
        trace.unlink(missing_ok=True)
    runner.safe_result(result, mon, startup)
    h.need(result['safety_ok'], 'unsafe worker')
    h.save(arm/'result.json', result)
    h.record(run, 'measured', arm=name, distinct=result['distinct'])
    return result


def decide(arms):
    reasons = []
    if [bool(a['lookup']) for a in arms] != [True, False, True]:
        reasons.append('lookup exposure mismatch')
    if not all(a['distinct'] > 1 for a in arms[::2]):
        reasons.append('divergence not reproduced in both controls')
    if arms[1]['distinct'] > 1:
        reasons.append('divergence persists without lookup')
    return dict(passed=not reasons, reasons=reasons, screening_only=True,
                metrics=[{k:a[k] for k in ('distinct','lookup','passed','median_s','first')} for a in arms])
