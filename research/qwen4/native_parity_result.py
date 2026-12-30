"""Read private evidence only. A matching prefix never authorizes another launch or a score."""
import hashlib

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import deep256_isolation as isolation
import deep256_campaign_handoff as handoff
import native_arm_proof
import native_capture
import native_comparison
import native_inputs
import native_paging
import native_parity_plan as ticket
import run_native_smoke as smoke


# Output and the two boundary files have their own bounded, fd-based seals.
_PROOF = {'request.json': 0o400, 'owner.json': 0o400, 'receipt.json': 0o400,
          'safety.jsonl': 0o600, 'release.jsonl': 0o600, 'stderr.log': 0o600}


def _receipts(folder):
    hashes = {}
    for name, mode in _PROOF.items():
        path = folder/name
        size = guard.owned(path, mode=mode).st_size
        require(size <= 4 << 20 and (size or name == 'stderr.log'), 'invalid native proof size')
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def arm_proof(run, plan, arm, earlier, seals):
    folder = run/'comparison'/arm
    guard.owned(folder, directory=True, mode=0o700)
    files = _receipts(folder)
    proof = native_arm_proof.verify(folder, *ticket.command(run, plan, arm), plan['boot'])
    require(files == _receipts(folder), 'native arm receipts changed')
    require(all(old['proof']['last'] < proof['first'] and
                all(old['proof'][k] != proof[k] for k in ('invocation', 'unit')) for old in earlier),
            'overlapping or repeated worker generation')
    bundle = native_capture.read(folder, seals)
    require(proof['bytes'] == len(bundle['output']), 'output not bound to worker receipt')
    record = dict(arm=arm, seals=seals, files=files, proof=proof)
    return record, bundle


def trust(plan, records):
    require(records and [r['arm'] for r in records] == list(native_inputs.ORDER[:len(records)]),
            'incomplete or reordered arm inventory')
    return dict(plan=guard.digest(plan['diagnostic']), arms={r['arm']: r['seals'] for r in records})


def _release(evidence, owner, host):
    start, *samples = evidence.rows('comparison/release.jsonl')
    require(start['owner'] == owner and guard._time(start['stopped']) and len(samples) >= 10,
            'missing outgoing drain')
    for i, row in enumerate(samples[-10:], 1):
        require(type(row['count']) is int and row['count'] == i and row['drained'] is True and
                handoff._inactive(row['unit'], owner) and row['sockets'] == row['gpu'] == [] and
                row['memory']['mem_available_bytes'] >= 52 << 30 and row['paging']['violations'] == [],
                'unverified outgoing drain')
        # Host read warnings veto any timing; they are not a worker swap event.
        host.sample(row['memory'], late=True, gap=handoff.GAP if i > 1 else None)


def _host(evidence, plan, records, attempt, finish):
    paging = evidence.sealed('comparison/paging.json')
    trace = evidence.sealed('comparison/native-paging.json')
    recorder = native_paging.Trace()
    recorder.rows = trace['samples']
    require(recorder.report(paging) == trace, 'incomplete native observer')
    # The observer starts after collector suspension. Do not equate its start
    # with the earlier interruption charge, or compare clocks across domains.
    first, last = paging['baseline']['end_ns'], paging['last']['end_ns']
    seconds = (last-first)/1e9
    gaps = [b['end_ns']-a['end_ns'] for a, b in zip(recorder.rows, recorder.rows[1:])]
    require(0 < seconds <= finish['elapsed'] and gaps and min(gaps) > 0 and
            max(gaps) == paging['max_elapsed_ns'] and recorder.rows[0]['boot'] == plan['boot'] and
            all(recorder.rows[i]['host'] == [paging[key]['pswpin'], paging[key]['pswpout']]
                for i, key in ((0, 'baseline'), (-1, 'last'))), 'uncovered observer interval')
    host = handoff._Host(paging, plan['boot'], seconds, clean=not paging['warning'])
    _release(evidence, plan['predecessor'], host)
    require(host.end/1e9 < records[0]['proof']['first'] and records[-1]['proof']['last'] < last/1e9,
            'arm outside observer or outgoing drain')
    terminal = evidence.sealed('recovery/terminal.json')
    start = attempt['terminal']
    require(terminal['scope'] == start['scope'] == plan['scope'] and terminal['oom'] == start['oom'] and
            terminal['pswpout'] == start['pswpout'] and terminal['pswpin'] >= start['pswpin'],
            'terminal identity, OOM or write violation')
    admission = evidence.sealed('admission.json')
    require(admission == attempt['admission'], 'admission changed')
    before = admission['end']
    final = evidence.sealed('recovery/host-final.json')
    after = final['end']
    require(before['pswpin'] <= paging['baseline']['pswpin'] <= paging['last']['pswpin'] <= after['pswpin']
            and all(before[k] == paging['baseline'][k] == paging['last'][k] == after[k]
                    for k in ('pswpout', 'oom_kill')), 'unexplained host counter change')
    return dict(observer_samples=paging['samples'], observer_warning=paging['warning'],
                swap_in_pages=after['pswpin']-before['pswpin'], swap_out_pages=after['pswpout']-before['pswpout'],
                clean=final['clean'], terminal_swap_in=terminal['pswpin']-start['pswpin'])


def handback(run, plan, panel, attempt):
    evidence = handoff._Evidence(run)
    require(evidence.sealed('plan.json') == plan and evidence.sealed('attempt.json') == attempt and
            guard.digest(evidence.sealed('comparison/panel.json')) == guard.digest(panel), 'replaced capture')
    records = panel['records']
    trust(plan, records)
    started = evidence.sealed('admission-start.json')
    require(started['plan'] == attempt['plan'] and started['boot'] == plan['boot'] and
            plan['at'] <= started['at'] <= attempt['at']-5, 'unbound or incomplete headroom observation')
    ledger = ticket.Ledger(run, attempt, plan)
    reservation, finish = evidence.rows(ticket.TRACK+'.jsonl')
    require(reservation == evidence.sealed(ticket.TRACK+'.json') and reservation['event'] == 'reserve' and
            reservation['at'] == attempt['at'] and reservation['issue'] == ticket.ISSUE and
            reservation['plan'] == guard.digest(plan), 'different parity reservation')
    ledger._replay([reservation, finish])
    original, returned = handoff._restored(evidence, plan['boot'])
    router = evidence.sealed('comparison/router-after.json')
    require(original == plan['predecessor'] and evidence.sealed('comparison/router-before.json') == plan['router']
            and guard._time(evidence.sealed('comparison/router-closed.json')['at']), 'wrong predecessor or router')
    public = evidence.sealed('recovery/verified.json')
    stock = evidence.sealed('recovery/stock.json')
    pollers = evidence.sealed('recovery/pollers.json')
    require(attempt['at'] <= pollers['start'] < finish['at'] <= pollers['end'] <= public['at']
            <= attempt['at']+ticket.CAP, 'uncovered handback or budget overrun')
    isolation.verify_pollers(evidence, 'recovery/', pollers['start'], finish['at'], track=ticket.TRACK)
    require(stock == dict(lane='idle', owner=returned, router=router, alias='qwen4-256k') and
            public['owner'] == returned and public['router'] == router and public['alias'] == stock['alias'] and
            public['public']['answer_sha256'] == guard.digest(smoke.PUBLIC_ANSWER) and
            public['public']['finish_reason'] == 'stop', 'public return not authenticated')
    host = _host(evidence, plan, records, attempt, finish)
    expected = 'rejected' if panel['difference'] or host['observer_warning'] else 'completed'
    require(finish['outcome'] == expected, 'wrong interruption disposition')
    return dict(ledger=finish['outcome'], elapsed_s=finish['elapsed'], returned_s=public['at']-attempt['at'],
                restored=True, host=host, files=evidence.files)


def replay(run, plan, panel, profile, reference):
    records = panel['records']
    trusted = trust(plan, records)
    bundles = {}
    for i, record in enumerate(records):
        arm = record['arm']
        check, bundle = arm_proof(run, plan, arm, records[:i], record['seals'])
        require(guard.digest(record) == guard.digest(check), 'changed native execution evidence')
        bundles[arm] = bundle
    options = dict(profile=profile, reference=reference)
    if panel['difference']:
        result = native_comparison.check_prefix(plan['diagnostic'], trusted, bundles, **options)
        require(result and result['difference'] == panel['difference'], 'unreproduced diagnostic difference')
        return result
    require(tuple(bundles) == native_inputs.ORDER, 'incomplete diagnostic is not parity')
    return native_comparison.compare(plan['diagnostic'], trusted, bundles, **options)
