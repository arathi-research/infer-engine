"""One policy intervention at a time; instrumented probes never feed the rate."""
from functools import partial
import hashlib
import json
from statistics import median

import deep256_campaign as c
import deep256_campaign_costs as costs
import deep256_campaign_exposure as exposure
import deep256_campaign_guard as guard
import deep256_campaign_mtp as mtp
import deep256_campaign_placement as placement
from deep256_campaign_overlap import TOOL_S, WARM_S, WRITER_S
from deep256_campaign_pairs import _aux
from deep256_campaign_stability import _case
from deep256_panel import need


MEASURED = ('A1', 'B1', 'B2', 'A2')
PROBES = ('A0', 'B0')
# Last writer flushes the native stream past the tool header. Never scored.
DIAGNOSTIC = (0, 1, 2, 3, 4, 5, 6, 23, 16)


def prepare(stock, run, track):
    fixed = track == guard.MINIMUM
    need(fixed or track in guard.POLICY_CAPS, 'unregistered policy')
    draft = track == 'draft-costs'
    baseline = mtp._Worker(stock, 'S')
    args = stock['args']
    need(args.count('--expert-cache') == 1 and args[args.index('--expert-cache')+1] == 'auto' and
         not any(flag.startswith(('--pcie', '--deterministic', '--adapt-', '--no-pool')) for flag in args),
         'unapproved placement settings')
    order = MEASURED + PROBES if draft else MEASURED
    setting = {'STRATA_SPEC_FIXED': '1'} if draft else {'STRATA_VERIFY_DEVICE_HITS': '0'}
    settings = {}
    if fixed:
        # Force the same integer share on both sides. A probe could otherwise
        # refine its fraction based on the very pool work that B removes.
        need(args.count('--resident-experts') == args.count('--expert-profile') == 1 and
             args.count('--prefill') == 1 and args[args.index('--prefill')+1] == 'auto',
             'wrong resident cache or prefill recipe')
        trial = dict(stock, args=[*args, '--pcie-frac', '0.15'])
        setting = {'STRATA_PCIE_MIN1': '1'}
    for label in order:
        env = setting.copy() if label.startswith('B') else {}
        if fixed:
            env['STRATA_VERIFY_DEVICE_HITS'] = '0'
        if label in PROBES:
            env['STRATA_SPEC_TRACE'] = str(run/'comparison'/label/'spec.tmp')
        settings[label] = env
    # Admission bounds: startup, complete panel or diagnostic, drained settle.
    panel_s = 50 if draft else 60
    phases = [30 + (30 if label in PROBES else panel_s) + 15 for label in order]
    checks = [c.checks(task) for task in c.tasks()]
    reserve = max(checks)*c.CHECK_SECONDS
    spec = dict(order=list(order), profile='SOLO', env=settings, command=baseline.command,
                diagnostic=list(DIAGNOSTIC) if draft else [], primary='verified/h', checks=checks, check_s=c.CHECK_SECONDS,
                cache_prompt=False, strata_checkpoint=False, retries=0,
                deadlines_s=dict(warm=WARM_S, writer=WRITER_S, tool=TOOL_S),
                minimum_s=20+sum(phases)+reserve, arm_s=min(phases)+reserve,
                remaining_s=[sum(phases[i:])+reserve for i in range(len(order))])
    if fixed:
        spec.update(trial=trial, command=mtp.Profile.SOLO.argv(trial))
    return spec


def _probe(chat, budget, emit, slots, abort, *, fixtures, manifest):
    rows = []
    for i in DIAGNOSTIC:
        if i == 0:
            name, body, limit = 'warm', c.off('Reply with exactly OK.', 32), WARM_S
        elif i == 23:
            name, body, limit = 'tool', c.tool_body(), TOOL_S
        else:
            task = c.tasks()[i-1]
            name, body, limit = task.name, c.off(task.prompt), WRITER_S
        row, _ = mtp._send(chat, budget, emit, fixtures, name, body, manifest[i], limit)
        emit(row)
        rows.append(row)
    return dict(probe=rows)


def _worker(win, label, measure, validate):
    folder = win.work/label
    plan = win.plan
    cfg = dict(plan['trial'], extra_env=plan['spec']['env'][label])
    trace = folder/'spec.tmp'
    try:
        panel = win.arm(label, cfg, measure, validate)
        if label in PROBES:
            need(trace.is_file(), 'missing diagnostic trace')
            guard.owned(trace, mode=0o600)
            with trace.open() as stream:
                reduced = costs.reduce_trace(stream, panel['probe'][:-1])
            # Keep only the token-free schedule after the transient trace is removed.
            from deep256_host import save
            save(folder/'schedule.json', reduced)
    finally:
        if label in PROBES:
            trace.unlink(missing_ok=True)
    return panel


def fixed_evidence(text, rows, log_sha256):
    return dict(drafts=exposure.audit('S', text, rows), placement=placement.observe_fixed(text, rows),
                log_sha256=log_sha256)


def audit(folder, panel, *, gpu_misses=False, fixed=False):
    log = folder/'engine.log'
    guard.owned(log, mode=0o600)
    data = log.read_bytes()
    text = data.decode()
    if 'probe' in panel:
        profile = placement._profile([' '.join(line.split()) for line in text.splitlines()], gpu_misses)
        return dict(placement=profile, schedule=json.loads((folder/'schedule.json').read_bytes()))
    rows = [panel['warm'], *panel['cases'], panel['tool']]
    digest = hashlib.sha256(data).hexdigest()
    if fixed:
        return fixed_evidence(text, rows, digest)
    return dict(drafts=exposure.audit('S', text, rows), placement=placement.audit(text, rows, gpu_misses=gpu_misses),
                log_sha256=digest)


def _drift(left, right):
    return {k: sum(x[k] != y[k] for x, y in zip(left, right, strict=True))
            for k in ('answer', 'verified', 'primary', 'holdout', 'code', 'generated', 'draft', 'route')}


def _unchanged(arms):
    matched = [triple for triple in zip(*(a['cases'] for a in arms), strict=True)
               if len({v['answer'] for v in triple}) == 1]
    if len(matched) < 6:
        return False
    for metric, reduce in (('ttft_s', median), ('visible_ttft_s', median), ('verdict_s', sum)):
        a, b, d = (reduce(row[i][metric] for row in matched) for i in range(3))
        if b > 1.03*min(a, d):
            return False
    return True


def check_minimum(label, evidence):
    """Stop at the first unexposed arm, before paying for the next worker."""
    need(label in MEASURED and tuple(evidence) == MEASURED[:MEASURED.index(label)+1],
         'invalid measured prefix')
    slots = evidence['A1']['placement']['expert_slots']
    for name, arm in evidence.items():
        p, d = arm['placement'], arm['drafts']
        need(all(type(p[k]) is int and p[k] >= 0 for k in
                 ('expert_slots', 'experts', 'hits', 'lookups', 'misses', 'pool_misses', 'offloaded',
                  'writers_with_misses', 'writers_offloaded')), 'invalid writer counters')
        need(0 < p['expert_slots'] == slots < p['experts'] == 10240 and
             (p['pool_workers'], p['prefill_max'], p['prefill_nt']) == (13, 3072, 8),
             'expert capacity or defaults changed')
        need(p['lookups'] >= 22 and p['pool_misses'] == p['lookups'] - p['hits'] and
             p['misses'] == p['pool_misses'] + p['offloaded'] and
             0 < p['writers_with_misses'] <= min(22, p['misses']) and
             p['writers_offloaded'] <= min(p['writers_with_misses'], p['offloaded']),
             'inconsistent writer counters')
        need(d['offers_by_writer'] == 22 and d['suffix_offers_by_writer'] > 0 and
             d['non_suffix_offers_by_writer'] > 0, 'missing writer draft source')
        if name.startswith('A'):
            need(p['offloaded'] == 0, 'unexpected control offload')
        else:
            need(20 * p['offloaded'] >= p['misses'] and p['writers_offloaded'] >= 6,
                 'insufficient minimum-one writer offload')


def evaluate(track, panels, manifest, evidence):
    fixed = track == guard.MINIMUM
    need(fixed or track in guard.POLICY_CAPS, 'unregistered policy')
    draft = track == 'draft-costs'
    expected = MEASURED + PROBES if draft else MEASURED
    need(tuple(panels) == MEASURED and set(evidence) == set(expected), 'incomplete policy bracket')
    if fixed:
        check_minimum(MEASURED[-1], evidence)
    else:
        profiles = {tuple(e['placement'][k] for k in ('expert_slots', 'experts', 'prefill_max', 'prefill_nt'))
                    for e in evidence.values()}
        need(len(profiles) == 1, 'expert capacity or prompt share changed')
        for label in MEASURED:
            placement_data = evidence[label]['placement']
            need(placement_data['misses'] > 0 and
                 (placement_data['offloaded'] > 0) == (not draft and label.startswith('B')),
                 'missing or unexpected writer offload')
    schedule = costs.compare(*(evidence[key]['schedule'] for key in PROBES)) if draft else None
    cases = {}
    checks = set()
    for label, panel in panels.items():
        checks.add((_aux(panel['warm'], manifest[0], 'warm', 'stop'),
                    _aux(panel['tool'], manifest[23], 'tool', 'tool_calls')))
        cases[label] = [_case(row, bound, i, False) for i, (row, bound) in
                        enumerate(zip(panel['cases'], manifest[1:23], strict=True))]
        need(panel['tool_s'] > 0 and sum(row['verdict_s'] for row in panel['cases']) + panel['tool_s']
             <= panel['wall_s']+1e-6 and all(row['queue_s'] == 0 and 0 < row['ttft_s'] <= row['reply_s'] <= row['verdict_s']
             for row in panel['cases']), 'invalid serial panel clock')
    need(len(checks) == 1, 'warm-up or tool drift')
    drift = {s: _drift(cases[s+'1'], cases[s+'2']) for s in 'AB'}
    stable = all(not v[k] for v in drift.values() for k in ('answer', 'verified', 'primary', 'holdout', 'code'))
    reports, contrasts = {}, {}
    for label in ('B1', 'B2'):
        arms = [panels[key] for key in ('A1', label, 'A2')]
        contrast = c.compare(arms, lossless=False)
        a, b, d = contrast.pop('reports')
        reports.update(A1=a, A2=d)
        reports[label] = b
        contrast['same_work'] = _unchanged(arms)
        contrast['equal_outputs'] = a['signature'] == b['signature'] == d['signature']
        contrasts[label] = contrast
    exposed = not draft or schedule['changed_writers'] > 0
    matched = stable and exposed and all(v['same_work'] for v in contrasts.values())
    speed = matched and all(v['passed'] and v['equal_outputs'] for v in contrasts.values())
    quality = matched and all(v['quality'] for v in contrasts.values())
    return dict(reports=reports, contrasts=contrasts, drift=drift, schedule=schedule, evidence=evidence,
                speed=bool(speed), quality=bool(quality), eligible=bool(speed or quality), passed=False)


def execute(window, fixtures, validate):
    def bracket(win):
        plan = win.plan
        spec = plan['spec']
        fixed = plan['track'] == guard.MINIMUM
        need(spec == dict(prepare(plan['cfg'], win.run, plan['track']), parent=spec['parent']) and
             plan['trial'] == spec.get('trial', plan['cfg']) and plan['argv'] == spec['command'] and
             c.manifest(fixtures) == plan['cases'], 'policy plan drift')
        panels, evidence, owners = {}, {}, set()
        for label, bound in zip(spec['order'], spec['remaining_s'], strict=True):
            win.budget(bound)
            measure = _probe if label in PROBES else mtp._measure
            panel = _worker(win, label, partial(measure, fixtures=fixtures, manifest=plan['cases']), validate)
            folder = win.work/label
            owner = json.loads((folder/'owner.json').read_bytes())['invocation']
            guard.require(owner and owner not in owners, 'reused worker generation')
            owners.add(owner)
            hybrid = plan['track'] == 'expert-placement' and label.startswith('B')
            evidence[label] = audit(folder, panel, gpu_misses=hybrid, fixed=fixed)
            if fixed:
                check_minimum(label, evidence)
            if label in MEASURED:
                panels[label] = panel
        return evaluate(plan['track'], panels, plan['cases'], evidence)

    return window.execute(bracket)
