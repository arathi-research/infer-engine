"""Join a replayed, locked remainder to the exact serving receipts. No launches."""
import hashlib
import json

import deep256_campaign_guard as guard
import deep256_campaign_effort as effort
import deep256_campaign_overlap as overlap
import deep256_campaign_prefix as prefix
import deep256_campaign_width as width
import deep256_traces as traces
from deep256_panel import need


ARM_FILES = ('owner.json', 'effective.json', 'end.json', 'cases.jsonl', 'release.jsonl',
             'worker.jsonl', 'safety.json', 'result.json', 'panel.json')


def _read(path, *, journal=False):
    guard.owned(path, mode=0o600 if journal else 0o400)
    return path.read_bytes()


def _json(path):
    return json.loads(_read(path))


def _sha(path):
    guard.owned(path, mode=0o600 if path.suffix == '.jsonl' else 0o400)
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reservations(directory, ledger, stop):
    """The caller holds guard.locked, which already replayed the full chain."""
    from deep256_campaign_handoff import predecessor

    predecessor(directory)
    rows = [json.loads(line) for line in _read(directory/'remainder.jsonl', journal=True).splitlines()]
    need(ledger.prev == guard.digest(rows[-1]), 'unmatched remainder snapshot')
    total, index = stop['elapsed'], {}
    for start, finish in zip(rows[1::2], rows[2::2], strict=True):
        total += finish['elapsed']
        index[start['track']] = (start, finish, total)
    need(total == ledger.used, 'different cumulative charges')
    return index


def _arms(work, order):
    found = {p.name for p in work.iterdir() if p.is_dir()}
    need(found == set(order[:len(found)]), 'unexpected or out-of-order arm directories')
    for label in order[:len(found)]:
        folder = work/label
        guard.owned(folder, mode=0o700, directory=True)
        private = folder/'private.json'
        need(not private.exists() and not private.is_symlink() and traces.released(folder), 'arm release not verified')
        yield folder


def rejected_digest(start, finish, paging, folders):
    # Fingerprint what survived an interrupted arm, never treat it as a score.
    receipts = []
    for folder in folders:
        files = {}
        for name in ARM_FILES:
            path = folder/name
            if path.exists() or path.is_symlink():
                files[name] = _sha(path)
        receipts.append(files)
    return guard.digest([start, finish, paging, receipts])


def _panel(folder, plan):
    result, panel = _json(folder/'result.json'), _json(folder/'panel.json')
    effective = _json(folder/'effective.json')
    need(effective == _json(folder/'end.json') and effective['cmd'] == plan['argv'] and
         effective['sha256'] == plan['binary'] and result['panel'] == guard.digest(panel) and
         result['cases'] == _sha(folder/'cases.jsonl') and
         result['safety'] == _json(folder/'safety.json') and not result['safety']['error'],
         'unbound serving arm')
    return panel


def _score(track, arms, spec):
    if track == 'effort':
        if arms and arms[-1]['status'] in effort.UNAVAILABLE:
            last = arms[-1]
            effort._verify(last, spec)
            return dict(passed=False, speed=False, quality=False, disposition='blocked',
                        reasons=[last['status']], stopped_at=last['worker'], first_pass=effort._first_pass(last))
        return effort.decide(arms, spec=spec)
    return {'cpu-overlap': overlap, 'mixed-prefix': prefix, 'duo': width, 'quad': width}[track].decide(arms)


def serving(directory, source, run, reservation, reviewed):
    start, finish, total = reservation
    plan = _json(run/'plan.json')
    track, spec = plan['track'], plan['spec']
    need(plan['campaign'] == str(directory) and plan['run'] == str(run) and plan['commit'] == source['code']
         and plan['after_paging'] == reviewed and plan['issue'] == start['issue'] == source['issue']
         and track == source['track'] == start['track'] and guard.digest(plan) == start['plan'],
         'wrong serving reservation or stale offline source')
    work = run/'comparison'
    guard.owned(work, mode=0o700, directory=True)
    paging = _json(work/'paging.json')
    need(not paging['violations'] and paging['swap_out_pages'] == 0 and finish['restored'] is True,
         'unsafe serving return')
    folders = list(_arms(work, spec['order']))
    path = run/'decision.json'
    if finish['outcome'] == 'rejected':
        need(not path.exists() and not path.is_symlink() and
             source['evidence'] == rejected_digest(start, finish, paging, folders), 'wrong rejected bracket evidence')
        return plan, 'rejected bracket'
    need(finish['outcome'] == 'completed' and not paging['warning'], 'not a scoreable bracket')
    raw = _read(path)
    decision = json.loads(raw)
    need(hashlib.sha256(raw).hexdigest() == source['evidence'] and decision['plan'] == start['plan'] and
         decision['charged_s'] == total and decision['remaining_s'] == guard.TOTAL-total and
         decision['deployment'] is False, 'wrong serving decision or charge')
    result = _score(track, [_panel(folder, plan) for folder in folders], spec)
    need(guard.digest(result) == guard.digest(decision['result']), 'serving score changed on replay')
    if track == 'mixed-prefix':
        return plan, 'isolation only'
    return plan, None if result['passed'] or result.get('quality') else 'did not pass coding gates'
