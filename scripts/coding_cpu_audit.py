"""Reconcile checkpoints with the serialized guard journal, not live service state."""
from collections import Counter
import hashlib
import json
from statistics import median


def _fields(event):
    return {k: v for k, v in event.items() if k not in ('event', 'at_ns')}


def _json_copy(value):
    # Runtime slot IDs and tuples become arrays in both persisted artifacts.
    return json.loads(json.dumps(value, allow_nan=False))

def reconcile(root, rows, cleanup, *, prefix_bytes=None):
    proof = {'verified': False, 'measured_batches': 0, 'switch_targets': [], 'gpu_samples_by_cell': []}
    def require(test, reason):
        if not test:
            raise ValueError(reason)
    try:
        if prefix_bytes is not None:
            require(type(prefix_bytes) is int and prefix_bytes > 0 and cleanup is None and
                    [(r['phase'],r['arm'],r['seed']) for r in rows] == [('screen','C',17),('screen','D',17)],
                    'checkpoint only allowed for the C17/D17 prefix')
        cells = {}
        for row in rows:
            if row.get('status') == 'measured':
                key = row['guard']['start_ns']
                require(key not in cells, 'duplicate measured batch identity')
                cells[key] = row
        digest = hashlib.sha256()
        selected = active = finished = pending_switch = None
        unscored = []
        preparations = 0
        with (root/'guard.jsonl').open('rb') as f:
            consumed = 0
            while prefix_bytes is None or consumed < prefix_bytes:
                line = f.readline()
                if not line:
                    break
                consumed += len(line)
                require(prefix_bytes is None or consumed <= prefix_bytes, 'prefix ends inside a journal event')
                digest.update(line)
                record = json.loads(line)
                if prefix_bytes is not None:
                    require(record['event']!='first_failure', 'guard failed before sealed gate checkpoint')
                name = record['event']
                require(finished is None, 'records after guard shutdown')
                if name == 'switch_post':
                    require(pending_switch is None and active is None, 'overlapping switch/batch')
                    pending_switch = record['target']
                    proof['switch_targets'].append(pending_switch)
                elif name == 'prepared':
                    selected = _fields(record)
                    preparations += 1
                    require((pending_switch == selected['preset']) if selected['switched'] else pending_switch is None,
                            'warm generation lacks corresponding switch event')
                    pending_switch = None
                elif name == 'batch_open':
                    require(active is None and selected and selected['generation']['invocation'] == record['invocation']
                            and selected['terminal'] == record['terminal'], 'batch opened on an unprepared generation')
                    active = record
                    workers, opened, closed = set(), Counter(), Counter()
                    gpu_samples = []
                    joins = []
                elif name == 'backend_accept_matched':
                    require(active is not None, 'backend accept outside measured cell')
                    joins.append(_fields(record))
                elif name == 'host_sample' and active is not None:
                    gpu_samples.append((record['start_ns'], record['end_ns'], record['generation'],
                                        record['gpu_utilization_pct']))
                elif name in ('worker', 'request_open', 'request_close'):
                    require(active is not None, 'worker activity outside batch')
                    pid = record['pid']
                    if name == 'worker':
                        workers.add(pid)
                    else:
                        require(pid in workers, 'unregistered PID in grant journal')
                        (opened if name == 'request_open' else closed)[pid] += 1
                elif name == 'batch_closed':
                    require(active and all(record[k] == active[k] for k in ('start_ns','arm','preset','invocation','terminal')),
                            'closed batch does not match opening')
                    row = cells.pop(record['start_ns'], None)
                    if row is not None:
                        require(record['valid'] is True and _fields(record) == _json_copy(row['guard'])
                                and selected == _json_copy(row['selection']), 'checkpoint disagrees with guard journal')
                        require(opened == closed == Counter(w['pid'] for w in record['windows'])
                                and sum(opened.values()) == record['actual_primary_requests'],
                                'grant events disagree with measured generation count')
                        evidence = record.get('accept_evidence') or {}
                        if 'joins' in evidence:
                            require(evidence['joins'] == joins, 'accept checkpoint differs from authenticated join journal')
                        if prefix_bytes is not None:
                            require(rows[proof['measured_batches']]['guard']['start_ns'] == record['start_ns'],
                                    'gate was not measured in its registered order')
                        proof['measured_batches'] += 1
                        if 'start' in row and 'end' in row:
                            a, b = row['start']*1e9, row['end']*1e9
                            busy = [pct for start, end, gen, pct in gpu_samples if a <= start <= end <= b
                                    and (gen or {}).get(record['preset']) == record['invocation']
                                    and type(pct) in (int, float) and 0 <= pct <= 100]
                            proof['gpu_samples_by_cell'].append({
                                'phase': row['phase'], 'arm': row['arm'], 'seed': row['seed'],
                                'warm_samples': len(busy), 'sampled_median_utilization_pct': median(busy) if busy else None,
                                'sampled_peak_utilization_pct': max(busy, default=None),
                                'fraction_of_samples_at_least_90pct': sum(v >= 90 for v in busy)/len(busy) if busy else None})
                    else:
                        unscored.append({'arm': record['arm'], 'valid': record['valid'], 'start_ns': record['start_ns']})
                    active = None
                elif name == 'finished':
                    finished = _fields(record)
        proof.update(guard_sha256=digest.hexdigest(), unscored_closures=unscored)
        require(not cells and active is None, 'missing batch close or scored checkpoint')
        if prefix_bytes is None:
            require(isinstance(cleanup, dict) and finished == _json_copy(cleanup), 'cleanup receipt not found in journal')
        else:
            require(consumed == prefix_bytes and finished is None and not unscored and preparations==2 and proof['measured_batches']==2 and
                    proof['switch_targets']==['iq3-accept-qual'], 'incomplete gate, intervening switch or premature finish')
            proof['guard_prefix_bytes'] = consumed
        require(pending_switch is None, 'switch request has no verified completion')
        require(not (all(r.get('status') == 'measured' for r in rows) and unscored), 'unaccounted measured batch')
        proof['verified'] = True
    except (AttributeError, KeyError, TypeError, OSError, ValueError) as exc:
        proof['reason'] = f'{type(exc).__name__}: {exc}'
    return proof
