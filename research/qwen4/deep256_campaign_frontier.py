"""One forced two-token diagnostic per cold worker. Never an answer or speed score."""
from functools import partial
import os
import re

import deep256_campaign as campaign
import deep256_campaign_exposure as exposure
import deep256_campaign_guard as guard
import deep256_campaign_mtp as mtp
import deep256_campaign_placement as placement
import deep256_campaign_policy as policy
from deep256_campaign_pairs import _aux
from deep256_forced_picks import END, compare_picks, read_picks
from deep256_forced_taps import compare_taps, read_taps
from deep256_panel import need
import deep256_route_boundaries as boundaries


FORCE = 'continuation.tmp'
FILES = {'STRATA_TAP_FILE': 'layers.tmp', 'STRATA_LOGPOS': 'prompt.tmp',
         'STRATA_FOLLOW_LOGPOS': 'follow.tmp', 'STRATA_ROUTE_DUMP': 'routes.tmp'}
_FOLLOW = re.compile(r'strata follow: 2 rows on the forced text, ([012]) of their picks were the forced token '
                     r'\(([0-9]+\.[0-9]{2})%\)')
# `--spec 4` includes the anchor; no suffix match is expected on this cold request.
_ARM = 30 + mtp.WARM_S + 15 + 5  # launch, request, drain, local reduction


def prepare(stock, run, track):
    need(track == guard.FRONTIER, 'wrong diagnostic')
    base = policy.prepare(stock, run, guard.MINIMUM)
    work = run / 'comparison'
    for label, env in base['env'].items():
        env.update({key: str(work / label / name) for key, name in FILES.items()})
        env.update(STRATA_TAP_LAYERS=','.join(map(str, range(39))), STRATA_LOGPOS_TOPK='2',
                   STRATA_FOLLOW=str(work / FORCE))
    return dict(order=base['order'], trial=base['trial'], command=base['command'], profile='SOLO',
                env=base['env'], primary='first_repeatable_position', prompts=1, forced=2, retries=0,
                cache_prompt=False, strata_checkpoint=False, deadline_s=mtp.WARM_S, arm_s=_ARM,
                minimum_s=20+4*_ARM, remaining_s=[n*_ARM for n in (4, 3, 2, 1)])


def tokens(fixtures, binding):
    body = campaign.off('Reply with exactly OK.', 32)
    prompt = list(fixtures.tok.encode(fixtures.render(body), parse_special=True))
    continuation = list(fixtures.tok.encode('OK<|im_end|>', parse_special=True))
    need(len(prompt) == binding['n'] == 28 and fixtures.measure(body) == (binding['render'], 28) and
         campaign.p.digest(body) == binding['request'] and len(continuation) == 2 and continuation[1] == END and
         continuation[:1] == list(fixtures.tok.encode('OK')), 'changed diagnostic sequence')
    return prompt + continuation


def _position(path, limit):
    try:
        st = guard.owned(path, mode=0o600)
    except FileNotFoundError:
        need(False, 'missing diagnostic file')
    need(st.st_size <= limit, 'oversized diagnostic file')
    return [st.st_dev, st.st_ino, st.st_size]


def _measure(chat, budget, emit, slots, abort, *, folder, fixtures, binding):
    taps = _position(folder / 'layers.tmp', 32 << 20)
    routes = _position(folder / 'routes.tmp', 1 << 20)
    row, _ = mtp._send(chat, budget, emit, fixtures, 'warm', campaign.off('Reply with exactly OK.', 32),
                       binding, mtp.WARM_S)
    emit(row)
    return dict(warm=row, taps=taps, routes=routes)


def _prompt_routes(stream, offset):
    # Native route output is buffered. The two decode windows flush the prompt;
    # unlike the independent decode counters the final dump tail may be partial.
    boundaries._region(stream, len(boundaries._STARTUP), boundaries._STARTUP)
    start = boundaries._cut(stream, offset)
    report = boundaries._region(stream, 3, (12, 12, 3))
    stop = stream.tell()
    need(stream.read(1), 'no delimiter after short prompt')
    stream.seek(start)
    first = None
    # 12-row windows split into A/B groups of six, interleaved by layer.
    for base, groups in ((0, 2), (12, 2), (24, 1)):
        for layer in range(40):
            for group in range(groups):
                line = boundaries._line(stream)
                misses = int(line.split(' ', 4)[3])
                if first is None and 2 <= misses and (misses * 38) >> 8 == 0:
                    first = [base+6*group, layer]
    need(stream.tell() == stop, 'mismatched prompt routing groups')
    policies = report['policies']
    return dict(planned_integer=policies['fraction']['entries']['pcie'],
                planned_minimum=policies['fraction_min1']['entries']['pcie'], first_possible_group=first)


def _text(path):
    size = _position(path, 16384)[2]
    with path.open('rb') as stream:
        data = stream.read(size+1)
    need(len(data) == size and data.isascii(), 'invalid diagnostic text')
    return data.decode('ascii')


def _reduce(folder, saved, ids):
    row = saved['warm']
    taps, routes = folder/'layers.tmp', folder/'routes.tmp'
    for path, key in ((taps, 'taps'), (routes, 'routes')):
        dev, ino, size = _position(path, 32 << 20)
        need([dev, ino] == saved[key][:2] and size > saved[key][2], 'replaced or missing diagnostic rows')
    picks = read_picks(_text(folder/'prompt.tmp'), _text(folder/'follow.tmp'), targets=ids[1:])
    with taps.open('rb') as stream:
        layers = read_taps(stream, offset=saved['taps'][2], inputs=ids[:-1], extra=row['native'].get('draft_n'))
    with routes.open('rb') as stream:
        prompt = _prompt_routes(stream, saved['routes'][2])
    return dict(picks=picks, taps=layers, prompt=prompt, panel=guard.digest(saved))


def audit(label, saved, binding, log, evidence):
    row = saved['warm']
    answer = _aux(row, binding, 'warm', 'stop')
    need(evidence['panel'] == guard.digest(saved) and answer == campaign.p.digest(['OK', '', '']) and
         row['n'] == 28 and row['out'] == 2, 'wrong forced response or evidence')
    lines = [' '.join(s.split()) for s in log.splitlines()]
    profile = placement._fixed_profile(lines)
    need(profile['expert_slots'] == 9400, 'diagnostic cache capacity changed')
    summaries = list(exposure._summaries(log))
    need(len(summaries) == 1, 'expected one forced request')
    (n, cached, fresh, out, accepted, offered), suffix = summaries[0]
    need((n, cached, fresh, out, accepted) == (28, 0, 28, 2, 0) and suffix is None and 1 <= offered <= 3
         and exposure._matches(row['native'], exposure._DRAFT_KEYS, (offered, accepted)),
         'unmatched diagnostic drafts or request')
    follow = placement._one(lines, 'strata follow:', _FOLLOW)
    matches = sum(r['forced_agrees'] for r in evidence['picks']['rows'][-2:])
    need(int(follow[1]) == matches and float(follow[2]) == 50 * matches, 'unmatched forced pick count')
    hit = placement._one(lines, 'strata serve: decode expert cache hit rate', placement._HITS)
    hits, lookups, offloaded = placement.decode_counts(hit[0])
    total = lookups + offloaded
    need(total == (out + offered)*320 and hits < total and (offloaded > 0) == label.startswith('B'),
         'wrong diagnostic fanout or unexposed policy')
    return dict(routes=total, hits=hits, pool=lookups-hits, offloaded=offloaded, **evidence['prompt'])


def compare(receipts, counters):
    need(set(receipts) == set(counters) == set(policy.MEASURED), 'incomplete forced bracket')
    picks = {label: row['picks'] for label, row in receipts.items()}
    taps = {label: row['taps'] for label, row in receipts.items()}
    return dict(passed=False, forced=True, counts=counters, picks=compare_picks(picks), taps=compare_taps(taps),
                evidence={label: guard.digest(row) for label, row in receipts.items()})


def execute(window, fixtures, validate):
    from deep256_host import guard as host_guard, save

    plan = window.plan
    binding = plan['cases'][0]
    spec = prepare(plan['cfg'], window.run, plan['track'])
    need(plan['spec'] == dict(spec, parent=plan['spec']['parent']) and
         campaign.manifest(fixtures) == plan['cases'], 'changed forced diagnostic')
    ids = tokens(fixtures, binding)
    payload = (','.join(map(str, ids[-2:])) + '\n').encode('ascii')

    def diagnostic(win):
        receipts, counters, owners = {}, {}, set()
        force = win.work / FORCE
        with force.open('xb') as stream:
            stream.write(payload)
            os.fchmod(stream.fileno(), 0o400)
        try:
            for label, required in zip(spec['order'], spec['remaining_s'], strict=True):
                win.budget(required)
                folder = win.work / label
                measure = partial(_measure, fixtures=fixtures, binding=binding, folder=folder)
                cfg = dict(plan['trial'], extra_env=spec['env'][label])
                try:
                    need(guard.owned(force, mode=0o400).st_size == len(payload) and force.read_bytes() == payload,
                         'changed continuation')
                    saved = win.arm(label, cfg, measure, validate)
                    owner = host_guard.load(folder/'owner.json')['invocation']
                    need(owner not in owners, 'reused worker')
                    owners.add(owner)
                    receipts[label] = _reduce(folder, saved, ids)
                    save(folder/'frontier.json', receipts[label])
                    log = folder / 'engine.log'
                    need(guard.owned(log, mode=0o600).st_size <= 4 << 20, 'oversized diagnostic log')
                    counters[label] = audit(label, saved, binding, log.read_text(), receipts[label])
                finally:
                    for name in FILES.values():
                        (folder/name).unlink(missing_ok=True)
        finally:
            force.unlink(missing_ok=True)
        return compare(receipts, counters)

    return window.execute(diagnostic)
