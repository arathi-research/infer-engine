#!/usr/bin/env python3
"""CPU-only replay of recorded decisions. Never starts a worker or executes recorded code."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import deep256_campaign as campaign
import deep256_campaign_capture as capture
import deep256_campaign_exposure as exposure
import deep256_campaign_frontier as frontier
import deep256_campaign_guard as guard
import deep256_campaign_pairs as pairs
import deep256_campaign_placement as placement
import deep256_campaign_policy as policy
import deep256_campaign_trace as trace
from deep256_campaign_profile import Profile
from deep256_campaign_remainder import ARM_FILES
import deep256_panel as panel
from deep256_panel import Invalid, need
import deep256_replay_drafts as drafts
import deep256_replay_routes as routes
import deep256_traces as traces


_SHA = re.compile('[0-9a-f]{64}')


def _read(path):
    mode = 0o400 if path.suffix == '.json' else 0o600
    size = guard.owned(path, mode=mode).st_size
    need(0 < size <= 4 << 20, 'empty or oversized receipt')
    with path.open('rb') as stream:
        raw = stream.read(size + 1)
    need(len(raw) == size and (mode == 0o400 or raw.endswith(b'\n')), 'partial receipt')
    return raw


def _rows(data):
    return [panel._json(line) for line in data.splitlines()]


def _absent(path):
    need(not path.is_symlink() and not path.exists(), 'unexpected decision or private residue')


def _snapshot(folder, probe, *, allow_warm_stop=False, forced=False):
    """Digest exactly the bytes interpreted below, in the published rejected-window format."""
    guard.owned(folder, mode=0o700, directory=True)
    for name in ('private.json', 'spec.tmp'):
        _absent(folder / name)
    if not probe:
        _absent(folder / 'schedule.json')
    files = (*ARM_FILES, 'engine.log', 'resources.jsonl')
    if allow_warm_stop and not (folder / 'panel.json').exists():
        # A failed warm-up exits before the panel, final attestation and result.
        # All three must be absent; authenticate every surviving receipt.
        absent = ('panel.json', 'end.json', 'result.json')
        for name in absent:
            _absent(folder / name)
        files = tuple(name for name in files if name not in absent)
    if probe:
        files += ('schedule.json',)
    if folder.name == capture.ARM:
        files += ('capture.json',)
    if folder.name == trace.ARM:
        files += ('trace.json', 'config.json')
    if forced:
        for name in frontier.FILES.values():
            _absent(folder / name)
        files += ('frontier.json',)
    hashes, data = {}, {}
    for name in files:
        raw = _read(folder / name)
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if name.endswith('.json'):
            data[name] = panel._json(raw)
        elif name == 'engine.log':
            data[name] = raw.decode()
        elif name in ('cases.jsonl', 'release.jsonl'):
            data[name] = _rows(raw)
    return hashes, data


def _archive(run, evidence, journal):
    need(_SHA.fullmatch(evidence) and _SHA.fullmatch(journal), 'invalid evidence digest')
    guard.owned(run, mode=0o700, directory=True)
    plan = panel._json(_read(run / 'plan.json'))
    issue, track = plan['issue'], plan['track']
    guard.private(run, run.parent, issue)
    directory = Path(plan['campaign'])
    guard.private(directory, run.parent)
    need(track in (*guard.POLICY_CAPS, guard.CAPTURE, guard.MINIMUM, guard.FRONTIER, guard.TRACE) and
         plan['run'] == str(run), 'wrong policy run')
    recorded, fixed = track in (guard.CAPTURE, guard.TRACE), track == guard.MINIMUM
    forced = track == guard.FRONTIER
    raw = _read(directory / (track + '.jsonl'))
    need(hashlib.sha256(raw).hexdigest() == journal, 'different campaign journal')
    start, finish = _rows(raw)
    need(start['event'] == 'reserve' and finish['event'] == 'finish' and
         start['track'] == finish['track'] == track and start['issue'] == finish['issue'] == issue and
         start['boot'] == finish['boot'] and start['plan'] == guard.digest(plan) and
         finish['prev'] == guard.digest(start) and finish['restored'] is True and
         (finish['outcome'] == 'rejected' or (recorded or fixed or forced) and finish['outcome'] == 'completed'),
         'unbound or unfinished policy archive')
    # freeze() adds the last released journal to the portable recipe. Bind
    # that actual file and the hash chain without opening a new ledger.
    parent = {'draft-costs': guard.STUDY, 'expert-placement': 'draft-costs',
              guard.CAPTURE: 'expert-placement', guard.MINIMUM: guard.CAPTURE, guard.FRONTIER: guard.MINIMUM,
              guard.TRACE: guard.ARITHMETIC}[track]
    previous = _read(directory / (parent + '.jsonl'))
    _, handback = _rows(previous)
    need(handback['event'] == 'finish' and handback['track'] == parent and handback['restored'] is True and
         start['prev'] == guard.digest(handback) and start['boot'] == handback['boot'] and
         start['at'] >= handback['at'] and (not fixed or handback['outcome'] == 'completed'),
         'different campaign predecessor')
    if finish['outcome'] == 'rejected':
        _absent(run / 'decision.json')
    work = run / 'comparison'
    guard.owned(work, mode=0o700, directory=True)
    paging = panel._json(_read(work / 'paging.json'))
    if forced:
        need(handback['outcome'] == 'rejected', 'wrong minimum-one predecessor')
        _absent(work / frontier.FORCE)
    if track == guard.TRACE:
        need(handback['outcome'] == finish['outcome'] == 'completed' and
             start == panel._json(_read(directory/(track+'.json'))) and
             start['seconds'] == plan['seconds'] == guard.limit(track) and
             0 < finish['elapsed'] == finish['at'] - start['at'] <= plan['seconds'], 'wrong trace handback')
        trace.verify(plan)
        expected = trace.recipe(plan['cfg'], run)
    else:
        handler = frontier if forced else capture if recorded else policy
        expected = handler.prepare(plan['cfg'], run, track)
    expected['parent'] = hashlib.sha256(previous).hexdigest()
    need(plan['profile'] == 'SOLO' and plan['seed'] == 173 and plan['trial'] == expected.get('trial', plan['cfg']) and
         plan['stock_argv'] == Profile.SOLO.argv(plan['cfg']) and
         plan['argv'] == expected['command'] and plan['spec'] == expected,
         'policy settings or predecessor changed')
    order = plan['spec']['order']
    found = {path.name for path in work.iterdir() if path.is_dir()}
    # The placement trial stopped after B1. Never invent absent arms. Scheduling
    # requires both entire diagnostic traces, after the four measured arms.
    required = 2 if track == 'expert-placement' else len(order)
    if fixed and finish['outcome'] == 'rejected':
        # A failed exposure gate ends the run immediately, even after A1.
        required = 1
    need(found == set(order[:len(found)]) and len(found) >= required, 'incomplete policy pair')
    labels = order[:len(found)]
    arms = {label: _snapshot(work / label, label in policy.PROBES, forced=forced,
                            allow_warm_stop=fixed and finish['outcome'] == 'rejected' and label == labels[-1])
            for label in labels}
    receipts = [hashes for hashes, _ in arms.values()]
    need(guard.digest([start, finish, paging, receipts]) == evidence, 'different window evidence')
    return plan, arms, finish, paging


def _handback(run, plan, finish, paging, receipt):
    work = run / 'comparison'
    old = plan['predecessor']
    release = _rows(_read(work / 'release.jsonl'))
    restored = panel._json(_read(work / 'restored.json'))
    verified = panel._json(_read(work / 'verified.json'))
    need(traces.drained(release) and release[0]['owner'] == old == panel._json(_read(work / 'before.json')) and
         verified == dict(idle=True, restarted=True, owner=restored) and
         restored['boot'] == old['boot'] == finish['boot'] and restored['unit'] == old['unit'] and
         restored['group'] == old['group'] and
         restored['invocation'] != old['invocation'] and not paging['violations'] and paging['swap_out_pages'] == 0,
         'unverified policy handback')
    if finish['outcome'] == 'completed':
        decision = panel._json(_read(run / 'decision.json'))
        need(not paging['warning'] and decision['deployment'] is False and decision['plan'] == guard.digest(plan)
             and guard.digest(decision['result']) == guard.digest(receipt)
             and finish['elapsed'] <= decision['charged_s'] <= guard.TOTAL
             and decision['remaining_s'] == guard.TOTAL - decision['charged_s'], 'unbound policy decision')


def _manifest(bindings):
    names = ['warm', *(t.name for t in campaign.tasks()), 'tool0', 'tool1']
    need([b['name'] for b in bindings] == names and len({b['request'] for b in bindings}) == len(names),
         'unmatched coding roster')
    for i, b in enumerate(bindings):
        need(_SHA.fullmatch(b['request']) and _SHA.fullmatch(b['render']) and type(b['n']) is int and
             b['cap'] == (32 if i == 0 else 768 if i <= 22 else 192) and
             0 < b['n'] <= panel.CONTEXT - b['cap'], 'invalid request binding')


def _worker(plan, label, data, hashes, baseline):
    effective, release, safety = data['effective.json'], data['release.jsonl'], data['safety.json']
    need(traces.drained(release) and release[0]['owner'] == data['owner.json'] and not safety['error'],
         'unreleased arm')
    binary = plan['binary']
    if plan['track'] == guard.TRACE:
        binary = trace.arm_digest(plan, label, data['config.json'])
    need(effective['cmd'] == plan['spec']['command'] and effective['sha256'] == binary and
         effective['env'] == baseline | plan['spec']['env'][label], 'worker policy mismatch')
    if 'panel.json' not in data:
        need(safety['gpu_free_min_mib'] >= 1536 and safety['mem_available_min'] >= 8 << 30 and
             safety['peak_cgroup_bytes'] > 0, 'unverified stopped worker')
        return None
    result, saved = data['result.json'], data['panel.json']
    need(effective == data['end.json'] and result['safety'] == safety, 'final worker evidence changed')
    need(result['panel'] == guard.digest(saved) and result['cases'] == hashes['cases.jsonl'],
         'unbound panel or request journal')
    if plan['track'] == guard.FRONTIER:
        rows = [saved['warm']]
    else:
        rows = saved['probe'] if label in policy.PROBES else [saved['warm'], *saved['cases'], saved['tool']]
    records = data['cases.jsonl']
    need(all(a['at'] < b['at'] for a, b in zip(records, records[1:])) and
         [{k: v for k, v in r.items() if k != 'at'} for r in records] == rows,
         'different or out-of-order request journal')
    return rows


def _rejected_warm(label, data, binding):
    """Count the single rejected auxiliary request, never reconstruct text or a writer."""
    records = data['cases.jsonl']
    need(len(records) == 1, 'not a warm-up-only stop')
    event = records[0]
    need(set(event) == {'event', 'name', 'finish', 'at', 'prompt_tokens', 'completion_tokens', 'cached_tokens'} and
         event['event'] == 'invalid_output' and event['name'] == binding['name'] == 'warm' and
         event['finish'] == 'stop' and all(type(event[k]) is int for k in
         ('prompt_tokens', 'completion_tokens', 'cached_tokens')), 'missing rejected warm-up')
    log = data['engine.log']
    lines = [' '.join(line.split()) for line in log.splitlines()]
    placement._fixed_profile(lines)
    summaries = list(exposure._summaries(log))
    counters = [(i, s) for i, s in enumerate(lines) if s.startswith('strata serve: decode expert cache hit rate')]
    need(len(summaries) == len(counters) == 1 and
         any(exposure._PROMPT.fullmatch(s) for s in lines[:counters[0][0]]), 'unmatched warm-up evidence')
    (n, cached, fresh, out, accepted, offered), _ = summaries[0]
    need(n == fresh == event['prompt_tokens'] == binding['n'] and cached == event['cached_tokens'] == 0 and
         0 < out == event['completion_tokens'] <= binding['cap'] and accepted <= offered and accepted < out,
         'wrong warm-up counts')
    hits, lookups, offloaded = placement.decode_counts(counters[0][1])
    total = lookups + offloaded
    need(total == (out + offered - accepted) * routes.LAYERS * routes.TOP_K, 'wrong warm-up fanout')
    return dict(arm=label, generated=out, offered=offered, accepted=accepted, routes=total, hits=hits,
                nonresident=total-hits, pool=lookups-hits, offloaded=offloaded)


def _probe(rows, bindings, log):
    # Native tracing stops at the tool header. Check its output and the ninth
    # (flush) request against the request log, not against an imaginary trace.
    for row, i, (counts, _) in zip(rows, policy.DIAGNOSTIC, exposure._summaries(log), strict=True):
        b = bindings[i]
        pairs._aux(row, b, 'tool' if i == 23 else b['name'], 'tool_calls' if i == 23 else 'stop')
        native = row['native']
        need(counts == (row['n'], 0, row['n'], row['out'], native.get('draft_n_accepted', 0),
                        native.get('draft_n', 0)), 'different native trace work')
    return rows[:-1]


def _cases(rows, bindings):
    pairs._aux(rows[0], bindings[0], 'warm', 'stop')
    pairs._aux(rows[-1], bindings[23], 'tool', 'tool_calls')
    return [pairs._case(r, b, i, False) for i, (r, b) in
            enumerate(zip(rows[1:-1], bindings[1:23], strict=True))]


def _counts(cases, observed):
    total = observed['lookups'] + observed['offloaded']
    return dict(writers=len(cases), verified=sum(c['verified'] for c in cases),
                generated=sum(c['generated'] for c in cases), verification_rows=total // (routes.LAYERS * routes.TOP_K),
                routes=total, hits=observed['hits'], nonresident=observed['misses'],
                pool=observed['pool_misses'], offloaded=observed['offloaded'])


def replay_campaign(run, evidence, journal):
    """Authenticate a closed campaign; output counts only, never a new verdict."""
    plan, arms, finish, paging = _archive(run, evidence, journal)
    bindings = plan['cases']
    _manifest(bindings)
    recorded, fixed = plan['track'] in (guard.CAPTURE, guard.TRACE), plan['track'] == guard.MINIMUM
    forced = plan['track'] == guard.FRONTIER
    first = plan['spec']['order'][0]
    baseline = arms[first][1]['effective.json']['env']
    if recorded or fixed or forced:
        baseline = dict(STRATA_ROUTE_TAIL_SKIP='0', STRATA_OFFLINE='1', STRATA_START_RETRIES='0',
                        STRATA_NO_PRESET='1', STRATA_KEEP_LEFTOVERS='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                        CUDA_VISIBLE_DEVICES='0')
    need(baseline.get('STRATA_ROUTE_TAIL_SKIP') == '0' and not
         {'STRATA_SPEC_FIXED', 'STRATA_SPEC_TRACE', 'STRATA_VERIFY_DEVICE_HITS'} & baseline.keys(),
         'confounded control policy')
    need(len({a['owner.json']['invocation'] for _, a in arms.values()}) == len(arms), 'reused worker')
    result = dict(kind=plan['track'], issue=plan['issue'], plan_sha256=guard.digest(plan),
                  journal_sha256=journal, evidence_sha256=evidence, original_outcome=finish['outcome'],
                  layer_routes_available=recorded)
    panels, schedules, probes, observations = {}, [], [], {}
    for label, (hashes, data) in arms.items():
        rows = _worker(plan, label, data, hashes, baseline)
        if rows is None:
            result['rejected_warmup'] = _rejected_warm(label, data, bindings[0])
            continue
        if forced:
            observations[label] = frontier.audit(label, data['panel.json'], bindings[0], data['engine.log'],
                                                 data['frontier.json'])
            continue
        if recorded:
            handler = trace if plan['track'] == guard.TRACE else capture
            receipt = data[label+'.json']
            _handback(run, plan, finish, paging, receipt)
            cases = _cases(rows, bindings)
            result['verified'] = sum(c['verified'] for c in cases)
            result[label] = handler.reduce(run/'comparison'/label, data['panel.json'], receipt,
                                           rows, data['engine.log'])
            return result
        if label in policy.PROBES:
            schedules.append(data['schedule.json'])
            probes.append(_probe(rows, bindings, data['engine.log']))
        elif fixed:
            observations[label] = policy.fixed_evidence(data['engine.log'], rows, hashes['engine.log'])
            observed = observations[label]['placement']
            panels[label] = dict(_counts(_cases(rows, bindings), observed),
                                 writers_offloaded=observed['writers_offloaded'])
        else:
            hybrid = plan['track'] == 'expert-placement' and label.startswith('B')
            exposure.audit('S', data['engine.log'], rows)
            observed = placement.observe(data['engine.log'], rows, gpu_misses=hybrid,
                                         routes_per_row=routes.LAYERS * routes.TOP_K)
            panels[label] = dict(_counts(_cases(rows, bindings), observed), logged_fractions=observed['fractions'])
    if forced:
        diagnostic = frontier.compare({label: data['frontier.json'] for label, (_, data) in arms.items()},
                                      observations)
        _handback(run, plan, finish, paging, diagnostic)
        return dict(result, frontier=diagnostic)
    if fixed:
        score = None
        if finish['outcome'] == 'completed':
            saved = {label: data['panel.json'] for label, (_, data) in arms.items()}
            score = policy.evaluate(guard.MINIMUM, saved, bindings, observations)
            result['score_sha256'] = guard.digest(score)
        _handback(run, plan, finish, paging, score)
    result['panels'] = panels
    if probes:
        result['drafts'] = drafts.replay(*schedules, receipts=probes)
        result['drafts']['matching_answers'] = sum(a['answer'] == b['answer'] for a, b in
                                                   zip(probes[0][1:-1], probes[1][1:-1], strict=True))
    return result


def replay_routes(path, sha256, windows, source, fraction, *, split12=False):
    """Hash the actual consumed stream and bind its independently expected cycle count."""
    need(_SHA.fullmatch(sha256) and source in ('native', 'synthetic') and type(windows) is int and
         0 < windows <= routes.MAX_LAYER_WINDOWS // routes.LAYERS, 'invalid route provenance')
    size = guard.owned(path, mode=0o400).st_size
    need(0 < size <= windows * routes.LAYERS * routes.MAX_LINE * (2 if split12 else 1), 'invalid dump size')
    digest = hashlib.sha256()

    def lines(stream):
        while raw := stream.readline(routes.MAX_LINE + 1):
            digest.update(raw)
            yield raw.decode('ascii')

    with path.open('rb') as stream:
        result = routes.replay(lines(stream), fraction=fraction, split12=split12)
    if split12:
        result['layout'] = 'split12'
    need(digest.hexdigest() == sha256 and result['windows'] == windows, 'different route capture')
    return dict(kind='routes', source=source, source_sha256=sha256, planned_only=True, **result)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, 'Invalid replay arguments. See --help.\n')


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='mode', required=True)
    archive = commands.add_parser('campaign', help='replay a released policy run or route capture', allow_abbrev=False)
    archive.add_argument('run', type=Path)
    archive.add_argument('--evidence-sha256', required=True)
    archive.add_argument('--journal-sha256', required=True)
    route = commands.add_parser('routes', help='simulate assignments from a sealed route dump', allow_abbrev=False)
    route.add_argument('dump', type=Path)
    route.add_argument('--sha256', required=True)
    route.add_argument('--windows', type=int, required=True)
    route.add_argument('--source', choices=('synthetic', 'native'), required=True)
    route.add_argument('--fraction', type=float, default=0.15)
    route.add_argument('--split12', action='store_true',
                       help='width 12 uses two adjacent six-row dispatches per layer; count logical windows')
    args = parser.parse_args(argv)
    try:
        if args.mode == 'campaign':
            result = replay_campaign(args.run.absolute(), args.evidence_sha256, args.journal_sha256)
        else:
            result = replay_routes(args.dump.absolute(), args.sha256, args.windows, args.source, args.fraction,
                                   split12=args.split12)
        print(json.dumps(dict(version=1, measured=False, deployment=False, **result),
                         sort_keys=True, allow_nan=False, separators=(',', ':')))
    except Invalid as error:
        print('Replay rejected:', error, file=sys.stderr)
        return 1
    except (OSError, RuntimeError, TypeError, ValueError, LookupError, AttributeError, OverflowError):
        # Never echo paths, recorded commands, input values or traceback excerpts.
        print('Replay rejected: invalid or unavailable evidence.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
