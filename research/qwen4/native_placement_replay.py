#!/usr/bin/env python3
"""Offline replay of the sealed #201 fixed-placement routes; not a performance estimate."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_replay_routes import TOP_K
import deep256_static_residency as placement
import native_boundary as boundary
import native_comparison
import native_inputs
import native_parity_plan as ticket
import native_parity_result as evidence
import run_native_smoke as smoke


PLAN = 'd92388015bba553945af49d7f17ec6c86a8e7478117f87a407ba19a0b69c506e'
LEDGER = 'e140a0a5565f28c01580fc5c33373b775260e2756fcafa1840fbf7621c051bbc'
PANEL = '9d82ac3bffa2923e5b8b6b10dbb56f1a5475dc8e24eb7a2180b26a30c91a609d'
OUTPUT = '394da63051fb7392fbcbd7034f47a357ca0655fcac8d6667cf78a5c0ef6ed3de'
PAGING = '56dc5e17a1e0d9aecf2368df4f3fa1370f7e9bb7e76e320bc35c5bc283565037'
RETURN = '21ed2fb00319838212e65ee277355181bde46803f593f14a6d5e6f862e011095'
HANDBACK = 'a7bb1edebac0a1259b9f540aa6b35e509e0540d9aa39ed2add0fa09c09e02b52'
RESULT = '256bf65311102a6ac4d4304a11802af2ae963abb0f653dffa326ee869791f86d'
MAX_SLOTS = 9350
PROFILE_NAME = 'expert-profile-40x256.bin'


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _sealed(path, digest=None, *, mode=0o400):
    guard.owned(path, mode=mode)
    data = path.read_bytes()
    if digest is not None and _sha(data) != digest:
        raise ValueError('sealed evidence digest mismatch')
    return data


def _json(path, digest=None):
    return json.loads(_sealed(path, digest), object_pairs_hook=boundary._pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def _canonical(path, digest):
    value = _json(path)
    if boundary.digest(value) != digest:
        raise ValueError('canonical evidence digest mismatch')
    return value


def _capture_profile(plan, raw):
    def arg(flag):
        argv = plan['argv']
        if argv.count(flag) != 1 or argv.index(flag) == len(argv) - 1:
            raise ValueError('unbound native worker argument')
        return argv[argv.index(flag) + 1]

    pack, native = Path(arg('--pack')), Path(arg('--native'))
    inputs = plan['inputs']
    # #134 independently checked this GGUF and v3 table against all 120
    # tensors. Bind both identities to #201's actual argv, not a path basename
    # or the STRP header (which supplies ranks, not tensor shapes or formats).
    if (not pack.is_absolute() or not native.is_absolute() or
            inputs.get(str(native), {}).get('sha') != smoke.TRUNK_SHA or
            inputs.get(str(pack/'native_experts.txt'), {}).get('sha') != down.PINS['native_layout'] or
            arg('--expert-slots') != str(smoke.SLOTS) or arg('--workers') != str(smoke.WORKERS)):
        raise ValueError('unsupported #201 model, layout or worker configuration')
    if _sha(raw) != inputs.get(str(pack/PROFILE_NAME), {}).get('sha'):
        raise ValueError('profile digest mismatch')
    return placement.read_profile(raw)


def replay(histories, order, original, budget):
    """Count grouped expert jobs and weighted route entries, not bytes transferred or time."""
    order = placement._order(order)
    if type(budget) is not int or not 1 <= budget <= MAX_SLOTS:
        raise ValueError(f'budget must be an integer from 1 through {MAX_SLOTS}')
    if type(original) is not list or len(original) != placement.LAYERS:
        raise ValueError('unsupported original map')
    expected = [[] for _ in range(placement.LAYERS)]
    ranks = [0] * placement.PAIRS
    for rank, pair in enumerate(order):
        ranks[pair] = rank
        if rank < smoke.SLOTS:
            layer, expert = divmod(pair, placement.EXPERTS)
            expected[layer].append(expert)
    if (original != expected or any(type(layer) is not list or
            any(type(expert) is not int for expert in layer) for layer in original)):
        raise ValueError(f'original map does not match ranked {smoke.SLOTS} slots')
    if type(histories) is not list or not histories:
        raise ValueError('missing histories')
    # Both candidates resize the authenticated ranking; neither substitutes a profile.
    slots = {'original': smoke.SLOTS, 'candidate_9350': MAX_SLOTS, 'candidate_selected': budget}
    per_policy = {name: [] for name in slots}
    total_windows = total_rows = 0
    for request in histories:
        if type(request) is not list or not request:
            raise ValueError('missing request windows')
        stats = {name: {'cpu_jobs': 0, 'cpu_rows': 0, 'cpu_active_windows': 0,
                        'cpu_active_layer_windows': 0, 'worst_layer_window_jobs': 0,
                        'worst_layer_window_rows': 0} for name in slots}
        position = request_jobs = 0
        for window in request:
            if type(window) is not dict:
                raise ValueError('invalid physical window')
            width = window.get('width')
            if (type(width) is not int or not 1 <= width <= 8 or
                    type(window.get('position')) is not int or window['position'] != position or
                    type(window.get('commit')) is not int or window['commit'] != width):
                raise ValueError('invalid or reordered physical windows')
            routes = window.get('routes')
            boundary._routes(routes, width, original)
            position += width
            total_windows += 1
            # One job per layer/window/pair, with as many rows as routed tokens.
            active = {name: False for name in slots}
            layer_chars = width * TOP_K * 4
            for layer in range(placement.LAYERS):
                base = layer * placement.EXPERTS
                start = layer * layer_chars
                counts = Counter(ranks[base + (int(routes[i:i+4], 16) & 255)]
                                 for i in range(start, start + layer_chars, 4))
                request_jobs += len(counts)
                for name, limit in slots.items():
                    jobs = rows = 0
                    for rank, count in counts.items():
                        if rank >= limit:
                            jobs += 1
                            rows += count
                    stat = stats[name]
                    stat['cpu_jobs'] += jobs
                    stat['cpu_rows'] += rows
                    stat['cpu_active_layer_windows'] += bool(jobs)
                    stat['worst_layer_window_jobs'] = max(stat['worst_layer_window_jobs'], jobs)
                    stat['worst_layer_window_rows'] = max(stat['worst_layer_window_rows'], rows)
                    active[name] |= bool(jobs)
            for name, stat in stats.items():
                stat['cpu_active_windows'] += active[name]
        total_rows += position
        for name, stat in stats.items():
            stat['resident_jobs'] = request_jobs - stat['cpu_jobs']
            stat['resident_rows'] = position * placement.LAYERS * TOP_K - stat['cpu_rows']
            per_policy[name].append(stat)
    summaries = {}
    for name, cases in per_policy.items():
        summary = summaries[name] = {}
        for key in cases[0]:
            values = [case[key] for case in cases]
            summary[key] = {'total': sum(values), 'min_request': min(values),
                            'max_request': max(values)} if not key.startswith('worst_') else max(values)
        for side in ('cpu', 'resident'):
            summary[f'{side}_blob_work_bytes'] = {
                key: jobs * down.BLOB_BYTES for key, jobs in summary[f'{side}_jobs'].items()}
    return {'requests': len(histories), 'windows': total_windows, 'committed_rows': total_rows,
            'route_entries': total_rows * placement.LAYERS * TOP_K, 'workers': smoke.WORKERS,
            'slots': slots, 'slot_bytes': down.BLOB_BYTES,
            'slab_bytes': {name: count * down.BLOB_BYTES for name, count in slots.items()},
            'policies': summaries, 'timing': False, 'deployment': False}


def read_capture(run, profile_path):
    """Authenticate all four #201 arms and return their one shared route history."""
    run = Path(run).absolute()
    guard.private(run, run.parent, ticket.ISSUE)
    plan = _canonical(run/'plan.json', PLAN)
    panel = _json(run/'comparison/panel.json', PANEL)
    attempt = _json(run/'attempt.json')
    # The journal is an append-only 0600 receipt, unlike sealed JSON artifacts.
    _sealed(run/(ticket.TRACK+'.jsonl'), LEDGER, mode=0o600)
    _sealed(run/'comparison/native-paging.json', PAGING)
    _sealed(run/'recovery/verified.json', RETURN)
    decision = _json(run/'diagnostic.json', RESULT)
    handback = _canonical(run/'handback.json', HANDBACK)
    if (panel.get('difference') is not None or decision.get('outcome') != 'equal' or
            decision.get('plan_sha256') != PLAN or decision.get('proof_sha256') != HANDBACK or
            decision.get('arms') != 4 or decision.get('restored') is not True):
        raise ValueError('incomplete or unsuccessful capture')
    if boundary.digest(evidence.handback(run, plan, panel, attempt)) != boundary.digest(handback):
        raise ValueError('handback replay mismatch')
    with Path(profile_path).open('rb') as profile:
        order = _capture_profile(plan, profile.read(placement._SIZE + 1))
    records = panel['records']
    if [r['arm'] for r in records] != list(native_inputs.ORDER):
        raise ValueError('missing or reordered arms')
    specs = plan['diagnostic']['specs']
    original = specs['A1']['residency']
    for i, record in enumerate(records):
        arm = record['arm']
        capture = _json(run/'comparison'/arm/'capture.json')
        checked, bundle = evidence.arm_proof(run, plan, arm, records[:i], record['seals'])
        if (boundary.digest(capture) != boundary.digest(record) or
                boundary.digest(checked) != boundary.digest(record) or _sha(bundle['output']) != OUTPUT):
            raise ValueError('arm proof mismatch')
        spec = specs[arm]
        _, history, heads = native_comparison._read(spec, bundle)
        if i == 0:
            reference, reference_heads = history, heads
        elif (spec['residency'] != original or heads != reference_heads or
              boundary.compare_equal_history(reference, history) is not None):
            raise ValueError('arm coverage or map differs')
    if ([sum(w['width'] for w in request) for request in reference] != [62, 55, 62, 56, 1102] or
            sum(map(len, reference)) != 245):
        raise ValueError('unexpected #201 coverage')
    return reference, order, original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='sealed #201 run directory')
    parser.add_argument('--profile', type=Path, required=True, help='original ranked STRP profile')
    parser.add_argument('--budget', type=int, required=True, help=f'selected exact slot count (1..{MAX_SLOTS})')
    args = parser.parse_args()
    try:
        histories, order, original = read_capture(args.run, args.profile)
        summary = replay(histories, order, original, args.budget)
        print(json.dumps({'arms': native_inputs.ORDER, 'replay': summary,
                          'interpretation': 'fixed-route coverage; jobs × blob size is not traffic or timing'},
                         sort_keys=True, allow_nan=False))
    except (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError):
        parser.exit(1, 'invalid or unavailable sealed #201 evidence\n')


if __name__ == '__main__':
    main()
