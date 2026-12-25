"""Decide only from matched, complete warm batches. A is the incumbent."""
from collections import Counter
from math import isclose, isfinite
import re
from statistics import median

BLOCKS = {17: 'ABEFCD', 29: 'DCFEBA', 43: 'EBAFDC'}
TASKS = {17: ('C02','C03','C04'), 29: ('C03','C04','C02'), 43: ('C04','C02','C03')}
HOLDOUT = {17: ('H01','H04'), 29: ('H04','H01')}
IQ_BLOCKS = {17: 'CD', 29: 'DC', 43: 'DC'}


def overlap(jobs, what):
    witnesses = []
    for j, outcome in jobs.items():
        for a in outcome['intervals']:
            if a['kind'] not in what:
                continue
            for k, other in jobs.items():
                if j == k:
                    continue
                for b in other['intervals']:
                    if b['kind'] == 'writer':
                        lo, hi = max(a['start'], b['start']), min(a['end'], b['end'])
                        if lo < hi:
                            witnesses.append({'task':j,'kind':a['kind'],'other_writer':k,'start':lo,'end':hi})
    return witnesses


def eligible(row):
    return (row['status'] == 'measured' and row.get('warm_s',0) > 0 and
            row.get('selection_verified') is True and row.get('guard',{}).get('valid') is True and
            set(row.get('jobs',{})) == set(row['tasks']) and
            all(not any(job.get(key) for key in ('safety_violation','infrastructure_invalid','resource_violation'))
                for job in row['jobs'].values()))


def compare(rows, challenger, control, seeds):
    lookup = {(r['arm'],r['seed']):r for r in rows}
    a = [lookup[control,s] for s in seeds]; b = [lookup[challenger,s] for s in seeds]
    if not all(eligible(r) for r in a+b):
        return {'complete':False,'beats':False,'reason':'missing or invalid matched evidence'}
    lost = [(r['seed'], t, field) for r,q in zip(a,b) for t in r['tasks'] for field in ('files_correct','passed')
            if r['jobs'][t][field] and not q['jobs'][t][field]]
    solves = lambda cells: sum(j['passed'] for r in cells for j in r['jobs'].values())
    wins = sum(q['warm_s'] < r['warm_s'] for r,q in zip(a,b))
    ratios = [q['warm_s']/r['warm_s'] for r,q in zip(a,b)]
    count = solves(b); base = solves(a)
    return {'complete':True,'lost':lost,'solves':count,'control_solves':base,'faster_seeds':wins,
            'paired_ratios':ratios,'median_ratio':median(ratios),
            'median_seconds_saved':median(r['warm_s']-q['warm_s'] for r,q in zip(a,b)),
            'beats':not lost and (count > base or (count == base and count > 0 and median(ratios) <= .9 and wins >= 2))}


def _parallel_slots(guard):
    proof = guard.get('slot_proof') or {}
    ids = proof.get('processing_ids', [])
    pids = proof.get('covering_worker_pids', [])
    start, end = proof.get('start_ns'), proof.get('end_ns')
    if not (type(start) is int and type(end) is int and 0 < start <= end and
            2 <= len(ids) == len(set(ids)) == guard.get('max_processing_slots') <= 3 and
            all(type(i) is int and i >= 0 for i in ids) and
            len(ids) <= len(set(pids)) == len(pids) <= 3):
        return False
    windows = guard.get('windows', [])
    if 'covering_grant_ids' in proof:
        # An instrumented worker can still own its grant after SSE completion
        # or before ACK. Only genuine transport spans can certify its slot.
        if not all(type(w.get('request_start_ns')) is int and type(w.get('transport_end_ns')) is int
                   and type(w.get('grant_id')) is int for w in windows):
            return False
        touch = [w for w in windows if w['request_start_ns'] <= end and start <= w['transport_end_ns']]
        return (all(w['request_start_ns'] <= start and end <= w['transport_end_ns'] for w in touch) and
                set(pids) == {w['pid'] for w in touch} and
                set(proof['covering_grant_ids']) == {w['grant_id'] for w in touch})
    if not all(type(w.get('open_ns')) is int and type(w.get('close_ns')) is int for w in windows):
        return False
    covering = {w['pid'] for w in windows if w['open_ns'] <= start and end <= w['close_ns']}
    touching = {w['pid'] for w in windows if w['open_ns'] <= end and start <= w['close_ns']}
    return covering == touching == set(pids)


def iq3_slots(rows, ownership_verified):
    expected = {(arm, seed) for seed, order in IQ_BLOCKS.items() for arm in order}
    if len(rows) != len(expected) or {(r['arm'],r['seed']) for r in rows} != expected:
        return 'inconclusive', {'complete':False,'beats':False,'reason':'missing or duplicate arm/seed'}
    if not all(tuple(r['tasks']) == TASKS[r['seed']] for r in rows):
        return 'inconclusive', {'complete':False,'beats':False,'reason':'unexpected task rotation'}
    matched = {(r['arm'],r['seed']):r for r in rows}
    proof = compare(rows,'D','C',(17,29,43))
    proof['pairs'] = [{'seed':s, **{a:matched[a,s].get('warm_s') for a in 'CD'}} for s in IQ_BLOCKS]
    if not proof['complete']:
        return 'inconclusive', proof
    if ownership_verified is not True:
        reason = 'campaign or final ownership unverified'
    elif not all(r['guard'].get('slot_samples',0) > 0 for r in rows):
        reason = 'slot samples missing'
    elif not (proof['solves'] or proof['control_solves']):
        reason = 'neither arm produced a verified solution'
    elif not any(_parallel_slots(r['guard']) for r in rows if r['arm']=='D'):
        reason = 'no same-sample parallel processing within owned request windows'
    else:
        return ('three_permits' if proof['beats'] else 'one_permit'), proof
    proof['reason'] = reason
    return 'inconclusive', proof


def screen(rows):
    judgments = {}; best = 'A'; rank = None
    for candidate in ('B','D','F'):
        comp = compare(rows,candidate,'A',BLOCKS); judgments[candidate] = {'vs_A':comp}
        if not comp['beats']:
            continue
        batches = [r for r in rows if r['arm'] == candidate]
        if candidate == 'D':
            control = compare(rows,'D','C',BLOCKS); judgments[candidate]['vs_C'] = control
            if (not control['complete'] or control['solves'] < control['control_solves'] or
                    not any(r['guard'].get('max_processing_slots',0) >= 2 for r in batches)):
                continue
        if candidate == 'F':
            b = compare(rows,'F','B',BLOCKS); e = compare(rows,'F','E',BLOCKS)
            judgments[candidate].update(vs_B=b,vs_E=e)
            if not b['beats'] or not e['complete'] or e['lost']:
                continue
        key = (-comp['solves'], comp['median_ratio'])
        if rank is None or key < rank:
            best,rank = candidate,key
    return best,judgments


def confirm(rows, candidate):
    proof = compare(rows,candidate,'A',HOLDOUT)
    if not proof['complete']:
        return False,proof
    totals = {a:sum(r['warm_s'] for r in rows if r['arm']==a) for a in ('A',candidate)}
    proof['combined_s'] = totals
    return (not proof['lost'] and (proof['solves'] > proof['control_solves'] or
            (proof['solves'] == proof['control_solves'] and proof['solves'] > 0 and totals[candidate] <= .9*totals['A']))),proof


def summary(rows):
    answer = {}
    for arm in sorted({r['arm'] for r in rows}):
        group = [r for r in rows if r['arm']==arm]
        measured = [r for r in group if eligible(r)]
        n = sum(j['passed'] for r in measured for j in r['jobs'].values())
        complete = len(group)==len(measured)
        answer[arm] = {'eligible_batches':len(measured),'planned_batches':len(group),'verified_solves':n,
                       'files_correct':sum(j['files_correct'] for r in measured for j in r['jobs'].values()),
                       'observed_processing_slots':max((r['guard']['max_processing_slots'] for r in measured
                                                        if r['guard'].get('slot_samples')), default=None),
                       'batches_with_check_writer_overlap':sum(bool(r['overlap_check_writer']) for r in measured),
                       'batches_with_adviser_writer_overlap':sum(bool(r['overlap_adviser_writer']) for r in measured),
                       'median_warm_s':median(r['warm_s'] for r in measured) if complete else None,
                       'seconds_per_verified_solution':sum(r['warm_s'] for r in group)/n if complete and n else None}
    return answer


def self_check():
    def row(arm,seed):
        return dict(arm=arm, seed=seed, tasks=TASKS[seed], status='measured', warm_s=10 if arm=='A' else 5,
                    guard={'valid':True,'max_processing_slots':3}, selection_verified=True,
                    jobs={j:{'passed':True,'files_correct':True} for j in TASKS[seed]})
    rows=[row(a,s) for s in BLOCKS for a in 'ABCDEF']
    assert screen(rows)[0]=='B'
    for r in rows:
        if r['arm']=='B': r['jobs']['C04']['files_correct']=False
        if r['arm']=='D': r['guard']={}
        if r['arm']=='F': r['selection_verified']=False
    assert screen(rows)[0]=='A'
    def panel():
        records = [row(a,s) for s,order in IQ_BLOCKS.items() for a in order]
        for r in records:
            d = r['arm']=='D'
            ids = list(range(3 if d else 1))
            pids = [20+i for i in ids]
            r.update(warm_s=8 if d else 10, overlap_check_writer=[], overlap_adviser_writer=[])
            r['guard'].update(slot_samples=3, max_processing_slots=len(ids),
                              slot_proof=dict(start_ns=4,end_ns=6,processing_ids=ids,covering_worker_pids=pids),
                              windows=[dict(pid=p,open_ns=1,close_ns=10) for p in pids])
        return records
    cells = panel()
    assert iq3_slots(cells, True)[0]=='three_permits'
    assert summary(cells)['C']['observed_processing_slots']==1
    assert iq3_slots(cells, False)[0]=='inconclusive'
    assert iq3_slots(cells[:-1], True)[0]=='inconclusive'
    assert iq3_slots(cells[:-1]+cells[:1], True)[0]=='inconclusive'
    for field in ('passed','files_correct'):
        cells = panel()
        cells[1]['jobs']['C02'][field]=False
        assert iq3_slots(cells, True)[0]=='one_permit'
    cells = panel()
    del cells[1]['guard']['valid']
    assert iq3_slots(cells, True)[0]=='inconclusive'
    cells = panel()
    for r in cells:
        if r['arm']=='D':
            r['guard']['windows'][0]['close_ns']=5
    assert iq3_slots(cells, True)[0]=='inconclusive'
    cells = panel()
    for r in cells:
        for job in r['jobs'].values():
            job['passed']=False
    assert iq3_slots(cells, True)[0]=='inconclusive'


def qualification_design():
    """Fixed execution order, independent of provisional results (grouped by model)."""
    panels = (('screen', TASKS), ('holdout', HOLDOUT))
    return [(phase, a, seed, tasks) for phase, panel in panels for seed, tasks in panel.items()
            for a in IQ_BLOCKS[seed]] + [
        (phase, 'B', seed, tasks) for phase, panel in panels for seed, tasks in panel.items()]


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _number(n):
    return type(n) in (int, float) and isfinite(n)


def _proof_of_pass(job, journal_units, consumed):
    from coding_cpu_episode import _real_receipt, ev
    t = job['task']
    heldout = t in HOLDOUT[17]
    judge = job['judge']
    _require(job['files_correct'] and judge['passed'] is True and job['contract_problems'] == []
             and job['failure'] is None, 'pass contradicts independent file/contract judgment')
    _require(ev.strict_json(job['final']) == {'task': t, 'status': 'complete', 'result': {'check': 'PASS '+t}},
             'raw final does not match contract')
    independent = {'smoke': judge['receipt']} if heldout else judge['checks']
    _require(independent, 'missing independent check')
    for name, oracle in independent.items():
        latest = next((e for e in reversed(job['events']) if e['tool'] == 'run_check' and e['name'] == name), None)
        _require(latest and _real_receipt(latest['result'], oracle, t, heldout), 'unverified named check')
        for r in (latest['result'],oracle):
            unit = r['sandbox_unit']+'.service'
            _require(unit in journal_units and unit not in consumed,
                     'check/oracle unit missing from the measured journal or reused')
            consumed.add(unit)


def qualification_cell(row, *, loaded_accept=False):
    """Validate one cell before checkpoint/admission to the comparison. Raise on missing receipts."""
    a, seed, phase = row['arm'], row['seed'], row['phase']
    panel = {'screen': TASKS, 'holdout': HOLDOUT}[phase]
    _require(a in ('B','C','D') and tuple(row['tasks']) == panel[seed] and eligible(row),
             'invalid cell, selection, or task rotation')
    _require(set(row['tags']) == set(row['tasks']) and len(set(row['tags'].values())) == len(row['tasks']),
             'missing/duplicate task tag')
    s, g = row['selection'], row['guard']
    wire = 'sglang-quality' if a == 'B' else ('iq3-accept-qual' if loaded_accept else 'strata-iq3')
    _require(s['verified'] is True and s['preset'] == g['preset'] == wire and g['arm'] == a
             and s['generation']['invocation'] == s['terminal']['invocation'] == g['invocation']
             and s['terminal']['passed'] is True and s['terminal'] == g['terminal']
             and s['warm']['answer'] == '7' and s['warm']['finish_reason'] == 'stop' and s['warm']['dispatches'] == 1,
             'inconsistent selection/generation receipt')
    _require(all(_number(row[k]) for k in ('start','end','warm_s','preparation_to_verdict_s')) and
             0 < row['start'] < row['end'] and isclose(row['warm_s'], row['end']-row['start'], abs_tol=1e-8)
             and row['preparation_to_verdict_s'] >= row['warm_s'], 'invalid batch clock')
    _require(_number(s['selection_to_answer_s']) and s['selection_to_answer_s'] > 0 and
             g['resources']['samples'] > 0 and all(_number(g['resources'][k]) and g['resources'][k] >= 0 for k in
                 ('min_mem_available_bytes','min_gpu_free_mib','peak_rolling_paging_bytes','peak_gpu_utilization_pct')),
             'missing preparation or resource sample')
    n = g['actual_primary_requests']
    windows = g['windows']
    _require(type(n) is int and n == len(windows) and g['observed_load_samples'] > 0 and
             g['logs'] and all(type(l['posts']) is int and l['posts'] >= 0 and l['end'] >= l['start'] and
                               re.fullmatch('[0-9a-f]{64}', l['sha256']) for l in g['logs']), 'missing count/log evidence')
    if a == 'B':
        _require(sum(l['posts'] for l in g['logs']) == n and 'native_counter' not in g and g['slot_samples'] == 0,
                 'SC4 log accounting or scheduler source mismatch')
    else:
        native = g['native_counter']
        _require(all(type(native[k]) is int for k in ('baseline','last_total','delta','grants')) and
                 0 <= native['baseline'] and native['last_total']-native['baseline'] == native['delta'] ==
                 native['grants'] == n and g['slot_samples'] > 0, 'missing IQ3 native/slot reconciliation')
    writer_spans = {}
    consumed_units = set()
    for t, j in row['jobs'].items():
        _require((j['task'],j['arm'],j['seed'],j['tag']) == (t,a,seed,row['tags'][t]) and
                 type(j['passed']) is bool and type(j['files_correct']) is bool and
                 all(j[k] is False for k in ('infrastructure_invalid','safety_violation','resource_violation')),
                 'unbound task or nonboolean verdict')
        _require(row['start'] <= j['start'] <= j['end'] <= row['end'] and type(j['pid']) is int,
                 'invalid job interval')
        _require(j['pid'] not in writer_spans and _number(j['worker_cpu_s']) and j['worker_cpu_s'] >= 0 and
                 all(_number(j['metrics']['permit_wait_s'][k]) and j['metrics']['permit_wait_s'][k] >= 0
                     for k in ('gpu','check')), 'invalid worker or queue attribution')
        writer_spans[j['pid']] = []
        last = j['start']
        for i in j['intervals']:
            _require(i['kind'] in ('writer','check','judge','file') and i['pid'] == j['pid'] and
                     i['task'] == t and last <= i['start'] <= i['end'] <= j['end'], 'invalid raw job interval')
            last = i['end']
            if i['kind'] == 'writer':
                _require(i['wire'] == wire and i['backend'] == 'gpu', 'wrong writer route')
                writer_spans[j['pid']].append((round(i['start']*1e9),round(i['end']*1e9)))
        _require(any(i['kind'] == 'judge' for i in j['intervals']), 'missing independent judge interval')
        if j['passed']:
            _proof_of_pass(j, g['check_accounting']['journal_units'], consumed_units)
    _require({p:len(v) for p,v in writer_spans.items() if v} == Counter(w['pid'] for w in windows)
             and len({w['grant_id'] for w in windows}) == n,
             'writer and grant inventory disagree')
    offsets = Counter()
    for w in windows:
        p = w['connected']
        pid = w['pid']
        start,end = writer_spans[pid][offsets[pid]]
        offsets[pid] += 1
        _require(w['open_ns'] <= start+1 and start-1 <= w['request_start_ns'] and
                 w['transport_end_ns'] <= end+1, 'worker transport span disagrees with its raw writer interval')
        _require(w['open_ns'] <= p['at_ns'] <= w['request_start_ns'] <= w['transport_end_ns'] <=
                 w['release_requested_ns'] <= w['close_ns'] and p['peer_port'] == 8090 and p['cookie'] > 0,
                 'missing worker transport span')
    blocked_fraction(row)  # Missing observer overhead is not a measured zero.


def blocked_fraction(row):
    """Union of real deferred-transition intervals inside the measured warm wall."""
    lo, hi = round(row['start']*1e9), round(row['end']*1e9)
    mark = lo
    duration = 0
    for w in sorted(row['guard']['grant_deferrals'], key=lambda x: x['start_ns']):
        start, end = w['start_ns'], w['end_ns']
        _require(type(start) is type(end) is int and 0 < start <= end, 'invalid fence deferral')
        duration += max(0, min(hi,end)-max(mark,start))
        mark = max(mark,end)
    return duration / (hi-lo)


def _request_overlap(row):
    g = row['guard']
    if not _parallel_slots(g):
        return False
    p = g['slot_proof']
    start, end = p['start_ns'], p['end_ns']
    cover = [w for w in g['windows'] if w['request_start_ns'] <= start and end <= w['transport_end_ns']]
    return (len({w['pid'] for w in cover}) >= len(p['processing_ids']) and
            set(p['covering_worker_pids']) == {w['pid'] for w in cover} and
            set(p.get('covering_grant_ids', ())) == {w['grant_id'] for w in cover})


def _contrast(rows, arm, base, seeds):
    out = compare(rows, arm, base, seeds)
    pairs = {a: {r['seed']:r for r in rows if r['arm']==a} for a in (arm,base)}
    out['pairs'] = [{'seed':s, **{a:pairs[a][s]['warm_s'] for a in pairs}} for s in seeds]
    totals = {a:sum(r['warm_s'] for r in by_seed.values()) for a,by_seed in pairs.items()}
    blocked = {a:median(blocked_fraction(r) for r in by_seed.values()) for a,by_seed in pairs.items()}
    out.update(total_warm_s=totals, relative_total_change=totals[arm]/totals[base]-1,
               median_blocked_wall_fraction=blocked, instrumentation_sensitive=abs(blocked[arm]-blocked[base]) > .05)
    return out


def _holdout_win(proof, arm, base):
    return (not proof['lost'] and (proof['solves'] > proof['control_solves'] or (
            proof['solves'] == proof['control_solves'] > 0 and
            proof['total_warm_s'][arm] <= .9*proof['total_warm_s'][base])))


def qualification(screen_rows, holdout_rows, verified, *, loaded_accept=False):
    """Never compare phases by position, silently collapse duplicate cells, or impute absent solves."""
    panels = {'screen':(screen_rows,TASKS),'holdout':(holdout_rows,HOLDOUT)}
    decision = dict(iq3_permits='inconclusive', model='insufficient_evidence', comparisons={},
                    practical_workflow=None, reasons=[], summaries={}, observed_pairs={})
    tags = Counter(tag for rows,_ in panels.values() for r in rows if isinstance(r.get('tags'),dict)
                   for tag in r['tags'].values() if isinstance(tag,str))
    usable = {}
    design_ok = True
    for phase,(rows,panel) in panels.items():
        expected = Counter((a,s) for a in 'BCD' for s in panel)
        counts = Counter((r.get('arm'),r.get('seed')) for r in rows)
        if counts != expected:
            decision['reasons'].append(phase+': missing, duplicate or unplanned cell')
            design_ok = False
        good = []
        for r in rows:
            try:
                _require(r.get('phase') == phase and tuple(r['tasks']) == panel[r['seed']], 'misclassified cell')
                _require(expected[r['arm'],r['seed']] == counts[r['arm'],r['seed']] == 1,
                         'arm/seed not uniquely preregistered')
                for t in r['tasks']:
                    tag = r['tags'][t]
                    _require(re.fullmatch('[0-9a-f]{16}', tag) and tags[tag] == 1, 'duplicate or malformed tag')
            except (KeyError,TypeError,ValueError) as exc:
                decision['reasons'].append(f'{phase} design: {exc}')
                design_ok = False
                continue
            try:
                qualification_cell(r, loaded_accept=loaded_accept)
            except (KeyError,TypeError,ValueError,RuntimeError,IndexError) as exc:
                decision['reasons'].append(f"{phase}/{r['arm']}/{r['seed']}: {r.get('reason') or str(exc)}")
                continue
            good.append(r)
        usable[phase] = good
        decision['summaries'][phase] = {a:_qualified_summary([r for r in good if r['arm']==a],
            sum(map(len,panel.values()))) for a in 'BCD'}
        pairs = decision['observed_pairs'][phase] = []
        index = {(r['arm'],r['seed']):r for r in good}
        for a,b in (('D','C'),('B','C')):
            for seed in panel:
                if (a,seed) in index and (b,seed) in index:
                    x,y = index[a,seed],index[b,seed]
                    pairs.append({'arms':[a,b],'seed':seed,'warm_s':{a:x['warm_s'],b:y['warm_s']},
                                  'relative_change':x['warm_s']/y['warm_s']-1})
    if verified is not True or not design_ok:
        decision['reasons'].append('ownership/return or frozen design unverified')
        return decision
    def matched(arm,base):
        by_phase={}
        for phase,(_,seeds) in panels.items():
            rows = [r for r in usable[phase] if r['arm'] in (arm,base)]
            if len(rows) != 2*len(seeds):
                return None
            by_phase[phase] = _contrast(rows, arm, base, seeds)
        return by_phase
    cd = matched('D','C')
    if cd:
        decision['comparisons']['D_vs_C'] = cd
        iq = [r for r in usable['screen'] if r['arm'] in 'CD']
        provisional,proof = iq3_slots(iq,True)
        decision['iq3_screen'] = {'provisional':provisional,'proof':proof}
        h = cd['holdout']
        if provisional == 'inconclusive' or not any(_request_overlap(r) for r in iq if r['arm']=='D'):
            decision['reasons'].append('IQ3 screen lacks verified solves or a genuine processing-overlap witness')
        elif provisional == 'one_permit':
            decision['iq3_permits'] = 'one_permit'
        elif not any(_request_overlap(r) for r in usable['holdout'] if r['arm']=='D'):
            decision['reasons'].append('no held-out two-slot witness inside genuine request spans')
        elif not _holdout_win(h,'D','C') or not h['solves']:
            decision['iq3_permits'] = 'one_permit'
        elif any(p['instrumentation_sensitive'] and p['solves']==p['control_solves'] for p in cd.values()):
            decision['reasons'].append('time-only permit comparison is instrumentation-sensitive')
        elif loaded_accept and (any(p['lost'] or p['instrumentation_sensitive'] for p in cd.values()) or
                                h['total_warm_s']['D'] > .9*h['total_warm_s']['C']):
            decision['iq3_permits'] = 'one_permit'
            decision['reasons'].append('D does not demonstrate a non-sensitive, lossless 10% holdout queue improvement')
        else:
            decision['iq3_permits'] = 'three_permits'
    for a,b,model in (('B','C','stock_sc4'), ('C','B','iq3')):
        both = matched(a,b)
        if not both:
            continue
        decision['comparisons'][a+'_vs_'+b] = both
        if decision['model'] == 'insufficient_evidence':
            decision['model'] = 'no_clear_winner'
        if (both['screen']['beats'] and _holdout_win(both['holdout'],a,b) and
            not any(p['instrumentation_sensitive'] and p['solves']==p['control_solves'] for p in both.values())):
            decision['model'] = model
    if decision['iq3_permits'] != 'inconclusive' or (loaded_accept and cd):
        selected = 'D' if decision['iq3_permits']=='three_permits' else 'C'
        comp = matched('B',selected)
        if comp:
            totals = {a:sum(p['total_warm_s'][a] for p in comp.values()) for a in ('B',selected)}
            fast = 'tie' if totals['B']==totals[selected] else min(totals, key=totals.get)
            decision['practical_workflow'] = {'arms':['B',selected],'description':'workflow, not engine-only',
                                              'comparisons':comp,'total_warm_s':totals,'faster_queue_completion':fast}
    return decision


def _qualified_summary(rows, planned):
    jobs = [j for r in rows for j in r['jobs'].values()]
    verified = sum(j['passed'] for j in jobs)
    times = [r['warm_s'] for r in rows]
    first = [min((j['start'] - r['start'] + j['metrics']['first_writer_content_s'] for j in r['jobs'].values()
                  if j['metrics'].get('first_writer_content_s') is not None), default=None) for r in rows]
    return dict(verified_solves=verified, files_correct=sum(j['files_correct'] for j in jobs),
                valid_instances=len(jobs), planned_instances=planned, eligible_batches=len(rows),
                median_warm_s=median(times) if times else None,
                seconds_per_verified_solve=sum(times)/verified if verified else None,
                median_time_to_first_writer_content_s=median(x for x in first if x is not None)
                    if any(x is not None for x in first) else None,
                batches=[dict(seed=r['seed'], warm_s=r['warm_s'], preparation_to_verdict_s=r['preparation_to_verdict_s'],
                    first_writer_content_s=ttft, time_to_warm_answer_s=r['selection']['selection_to_answer_s'],
                    observed_processing_ids=(r['guard'].get('slot_proof') or {}).get('processing_ids'),
                    blocked_wall_fraction=blocked_fraction(r), resources=r['guard']['resources'],
                    interval_seconds={k:sum(i['end']-i['start'] for j in r['jobs'].values() for i in j['intervals']
                                            if i['kind']==k) for k in ('writer','file','check','judge')},
                    worker_cpu_seconds=sum(j['worker_cpu_s'] for j in r['jobs'].values()),
                    permit_wait_seconds={k:sum(j['metrics']['permit_wait_s'][k] for j in r['jobs'].values())
                                         for k in ('gpu','check')}) for r,ttft in zip(rows, first)])
