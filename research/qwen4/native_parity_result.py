"""Read private evidence only. A matching prefix never authorizes another launch or a score."""
import hashlib

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import deep256_isolation as isolation
import deep256_campaign_handoff as handoff
import native_arm_proof
import native_capture
import native_comparison
import native_headroom
import native_inputs
import native_paging
import native_parity_plan as ticket
import run_native_smoke as smoke


# Captured output and its witnesses have their own bounded, fd-based seals.
_PROOF = {'request.json': 0o400, 'owner.json': 0o400, 'receipt.json': 0o400,
          'safety.jsonl': 0o600, 'release.jsonl': 0o600, 'stderr.log': 0o600}


def _receipts(folder, track):
    hashes = {}
    for name, mode in _PROOF.items():
        path = folder/name
        size = guard.owned(path, mode=mode).st_size
        limit = (8 if track == guard.NATIVE_LONG and name == 'safety.jsonl' else 4) << 20
        require(size <= limit and (size or name == 'stderr.log'), 'invalid native proof size')
        with path.open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return hashes


def arm_proof(run, plan, arm, earlier, seals, *, protocol=ticket, capture=native_capture):
    folder = run/'comparison'/arm
    guard.owned(folder, directory=True, mode=0o700)
    files = _receipts(folder, protocol.TRACK)
    proof = native_arm_proof.verify(folder, *protocol.command(run, plan, arm), plan['boot'],
                                    track=protocol.TRACK)
    require(files == _receipts(folder, protocol.TRACK), 'native arm receipts changed')
    require(all(old['proof']['last'] < proof['first'] and
                all(old['proof'][k] != proof[k] for k in ('invocation', 'unit')) for old in earlier),
            'overlapping or repeated worker generation')
    bundle = capture.read(folder, seals)
    require(proof['bytes'] == len(bundle['output']), 'output not bound to worker receipt')
    record = dict(arm=arm, seals=seals, files=files, proof=proof)
    return record, bundle


def trust(plan, records):
    order = native_inputs.execution_order(plan.get('track'))
    require(records and [r['arm'] for r in records] == list(order[:len(records)]),
            'incomplete or reordered arm inventory')
    return dict(plan=guard.digest(plan['diagnostic']), arms={r['arm']: r['seals'] for r in records})


def _release(evidence, owner, paging):
    start, *samples = evidence.rows('comparison/release.jsonl')
    base, end = paging['baseline'], paging['last']
    require(start['owner'] == owner and guard._time(start['stopped']) and len(samples) >= 10 and
            base['end_ns']/1e9 <= start['stopped'] < samples[0]['memory']['end_ns']/1e9,
            'missing outgoing drain or unbound stop')
    previous, count = base, 0
    for i, row in enumerate(samples):
        mem, unit = row['memory'], row['unit']
        require(handoff.paging.valid(dict(mem, boot=base['boot'])) and
                previous['end_ns'] < mem['end_ns'] < end['end_ns'] and
                (i == 0 or mem['end_ns'] - previous['end_ns'] < handoff.GAP) and
                previous['pswpin'] <= mem['pswpin'] <= end['pswpin'] and
                mem['pswpout'] == base['pswpout'] and mem['oom_kill'] == base['oom_kill'] and
                unit['InvocationID'] in ('', owner['invocation']) and row['paging']['violations'] == [],
                'unsafe or unordered outgoing observation')
        clean = (row['drained'] is True and handoff._inactive(unit, owner) and
                 row['sockets'] == row['gpu'] == [] and mem['mem_available_bytes'] >= 52 << 30)
        require(count < 10, 'extra observations after drain')
        count = count+1 if clean else 0
        require(type(row['count']) is int and row['count'] == count, 'unverified outgoing drain')
        previous = mem
    require(count == 10, 'incomplete outgoing drain')
    return previous['end_ns']/1e9


def _observer(paging, samples, boot):
    # Replay the actual rolling policy, not the older one-probe cumulative cap.
    policy = handoff.paging
    base, last = paging['baseline'], paging['last']
    require(paging['policy_id'] == policy.POLICY_ID and paging['policy_digest'] == policy.POLICY_DIGEST and
            paging['max_gap_ns'] == handoff.GAP and paging['page_size'] == 4096 and
            base['boot'] == last['boot'] == boot and paging['violations'] == [] and
            last['pswpout'] == base['pswpout'] and last['oom_kill'] == base['oom_kill'] and
            samples[0]['host'] == [base['pswpin'], base['pswpout']], 'unverified host policy or counters')
    observer = policy.Paging(paging['page_size'], base, max_gap_ns=handoff.GAP)
    warnings = worst = 0
    for i in range(1, len(samples)):
        sample = samples[i]
        event = observer.observe(dict(boot=sample['boot'], end_ns=sample['end_ns'], oom_kill=base['oom_kill'],
                                      pswpin=sample['host'][0], pswpout=sample['host'][1]))
        require(not event['violations'], 'host observer violation')
        warnings += event['warning']
        worst = max(worst, event['elapsed_ns'])
    require(observer.prev == last and worst == paging['max_elapsed_ns'] and
            observer.peak == paging['peak_window_bytes'] and observer.peak_interval == paging['peak_interval_bytes']
            and paging['warning'] is bool(warnings) and paging['warning_intervals'] == warnings,
            'inconsistent host observer summary')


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
    require(0 < seconds <= finish['elapsed'], 'uncovered observer interval')
    _observer(paging, recorder.rows, plan['boot'])
    previous = _release(evidence, plan['predecessor'], paging)
    for record in records:
        proof = record['proof']
        require(previous < proof['first'] < proof['last'] < last/1e9, 'overlapping or uncovered arm')
        previous = proof['last']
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
    native_headroom.check_quiet(admission['start'], before)
    counters = native_headroom._COUNTERS
    require(all(before[k] <= after[k] for k in counters) and
            final['clean'] is all(before[k] == after[k] for k in counters), 'inconsistent full-window pressure')
    require(before['pswpin'] <= paging['baseline']['pswpin'] <= paging['last']['pswpin'] <= after['pswpin']
            and all(before[k] == paging['baseline'][k] == paging['last'][k] == after[k]
                    for k in ('pswpout', 'oom_kill')), 'unexplained host counter change')
    return dict(observer_samples=paging['samples'], observer_warning=paging['warning'],
                swap_in_pages=after['pswpin']-before['pswpin'], swap_out_pages=after['pswpout']-before['pswpout'],
                clean=final['clean'], terminal_swap_in=terminal['pswpin']-start['pswpin'])


def _journal(evidence, plan, attempt, protocol):
    # Validate the sealed times. Offline readers neither have nor need a
    # currently spendable ledger on the original boot.
    protocol.validate(plan, attempt['plan'], attempt['at'])
    identity = dict(boot=plan['boot'], issue=protocol.ISSUE, track=protocol.TRACK)
    require(all(attempt[k] == v for k, v in identity.items()) and attempt['seconds'] == protocol.CAP,
            'wrong native attempt')
    reservation, finish = evidence.rows(protocol.TRACK+'.jsonl')
    start = dict(identity, event='reserve', at=attempt['at'], plan=attempt['plan'],
                 seconds=protocol.CAP, prev=guard.digest(attempt))
    require(reservation == evidence.sealed(protocol.TRACK+'.json') and
            guard.digest(reservation) == guard.digest(start), 'different native reservation')
    require(guard._time(finish['at']) and start['at'] < finish['at'] <= start['at']+protocol.CAP and
            finish['outcome'] in ('completed', 'rejected') and
            guard.digest(finish) == guard.digest(dict(identity, event='finish', prev=guard.digest(start),
                         at=finish['at'], elapsed=finish['at']-start['at'], outcome=finish['outcome'], restored=True)),
            'unsafe or incomplete interruption')
    return finish


def handback(run, plan, panel, attempt, *, protocol=ticket):
    evidence = handoff._Evidence(run)
    require(evidence.sealed('plan.json') == plan and evidence.sealed('attempt.json') == attempt and
            guard.digest(evidence.sealed('comparison/panel.json')) == guard.digest(panel), 'replaced capture')
    records = panel['records']
    trust(plan, records)
    proof = _return_evidence(evidence, plan, records, attempt, protocol)
    expected = 'rejected' if panel['difference'] or proof['host']['observer_warning'] else 'completed'
    require(proof['ledger'] == expected, 'wrong interruption disposition')
    return proof


def _return_evidence(evidence, plan, records, attempt, protocol):
    """Authenticate restoration independently of whether a panel was completed."""
    started = evidence.sealed('admission-start.json')
    require(started['plan'] == attempt['plan'] and started['boot'] == plan['boot'] and
            plan['at'] <= started['at'] <= attempt['at']-5, 'unbound or incomplete headroom observation')
    finish = _journal(evidence, plan, attempt, protocol)
    original, returned = handoff._restored(evidence, plan['boot'])
    router = evidence.sealed('comparison/router-after.json')
    require(original == plan['predecessor'] and evidence.sealed('comparison/router-before.json') == plan['router']
            and guard._time(evidence.sealed('comparison/router-closed.json')['at']), 'wrong predecessor or router')
    public = evidence.sealed('recovery/verified.json')
    stock = evidence.sealed('recovery/stock.json')
    pollers = evidence.sealed('recovery/pollers.json')
    require(attempt['at'] <= pollers['start'] < finish['at'] <= pollers['end'] <= public['at']
            <= attempt['at']+protocol.CAP, 'uncovered handback or budget overrun')
    isolation.verify_pollers(evidence, 'recovery/', pollers['start'], finish['at'], track=protocol.TRACK)
    require(stock == dict(lane='idle', owner=returned, router=router, alias='qwen4-256k') and
            public['owner'] == returned and public['router'] == router and public['alias'] == stock['alias'] and
            public['public']['answer_sha256'] == guard.digest(smoke.PUBLIC_ANSWER) and
            public['public']['finish_reason'] == 'stop', 'public return not authenticated')
    host = _host(evidence, plan, records, attempt, finish)
    return dict(ledger=finish['outcome'], elapsed_s=finish['elapsed'], returned_s=public['at']-attempt['at'],
                restored=True, host=host, files=evidence.files)


def read_arms(run, plan, records, read_arm):
    bundles = {}
    for i, record in enumerate(records):
        arm = record['arm']
        check, bundle = read_arm(run, plan, arm, records[:i], record['seals'])
        require(guard.digest(record) == guard.digest(check), 'changed native execution evidence')
        bundles[arm] = bundle
    return bundles


def decision(plan, captured, proof, verdict):
    return dict(plan_sha256=guard.digest(plan), proof_sha256=guard.digest(proof), arms=len(captured['records']),
                interruption=proof['ledger'], restored=proof['restored'], host=proof['host'], **verdict)


def replay(run, plan, panel, profile, reference):
    records = panel['records']
    trusted = trust(plan, records)
    bundles = read_arms(run, plan, records, arm_proof)
    options = dict(profile=profile, reference=reference)
    if panel['difference']:
        result = native_comparison.check_prefix(plan['diagnostic'], trusted, bundles, **options)
        require(result and result['difference'] == panel['difference'], 'unreproduced diagnostic difference')
        return result
    require(tuple(bundles) == native_inputs.ORDER, 'incomplete diagnostic is not parity')
    return native_comparison.compare(plan['diagnostic'], trusted, bundles, **options)
