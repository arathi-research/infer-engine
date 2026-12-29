"""Join successful graph launches, native summaries and authenticated request receipts."""
import os
import re

import deep256_agent_qwen as qwen
import deep256_campaign_down as down
import deep256_campaign_exposure as exposure
import deep256_campaign_guard as guard
import deep256_campaign_placement as placement
from deep256_campaign_profile import Profile
import deep256_cta_panel as panel
import deep256_isolation as isolation
from deep256_isolation import handoff
from deep256_panel import need
import deep256_traces as traces

_LAUNCH = re.compile(r'deep256 cta256: launch ([1-9][0-9]*) ([0-9]+) ([0-9]+)')
_ENV = dict(STRATA_START_RETRIES='0', STRATA_NO_PRESET='1', STRATA_KEEP_LEFTOVERS='1',
            CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID', STRATA_ROUTE_TAIL_SKIP='0', STRATA_OFFLINE='1')


def dispatch(text, candidate):
    # The summary ends one serial response. Startup, warmup, tool and seed
    # launches cannot establish exposure on either graded coding workload.
    completed = samples = 0
    phases = {name: dict(samples=0, n512=0, n8192=0) for name in ('short', 'long')}
    for line in text.splitlines():
        if line.lstrip().startswith('strata serve: prompt ') and exposure._PROMPT.fullmatch(' '.join(line.split())):
            completed += 1
        if 'deep256 cta256:' not in line:
            continue
        match = _LAUNCH.fullmatch(line.strip())
        need(candidate and match, 'unexpected CTA dispatch or native error')
        serial, small, large = map(int, match.groups())
        need(serial == 1+32*samples and 0 < small+large <= 262144, 'invalid graph launch sequence')
        samples += 1
        phase = 'short' if 1 <= completed <= 22 else 'long' if 25 <= completed <= 30 else None
        if phase:
            phases[phase]['samples'] += 1
            phases[phase]['n512'] += small
            phases[phase]['n8192'] += large
    need(completed == 31 and (not candidate or all(p['n512'] and p['n8192'] for p in phases.values())),
         'missing measured two-shape dispatch')
    return dict(samples=samples, **phases)


def native(text, rows, candidate):
    witness = dispatch(text, candidate)
    summaries = list(exposure._summaries(text))
    need(len(summaries) == len(rows) == 31, 'incomplete native request evidence')
    for row, (counts, _) in zip(rows, summaries, strict=True):
        native = row['native']
        expected = (row['n'], row['cached'], native['prompt_n'], row['out'],
                    native.get('draft_n_accepted', 0), native.get('draft_n', 0))
        need(counts == expected and counts[0] == counts[1]+counts[2] and counts[4] <= min(counts[3], counts[5]),
             'native prompt, output or acceptance drift')
    lines = placement._lines(text, rows[:24])
    profile = placement._profile(lines, gpu_misses=False)
    need(profile['pool_workers'] == 13 and profile['experts'] == 10240 and
         any(line.startswith('native dense: STRATA_Q8_INPLACE=1 packed 190 Q8_0 matrices in-place ')
             for line in lines), 'different packed loader or worker policy')
    # Require both sources on measured short writers, not merely an enabled flag.
    suffix = [s[2] if s else 0 for _, s in summaries[1:23]]
    offers = [counts[5] for counts, _ in summaries[1:23]]
    need(all(0 <= s <= n and n > 0 for s, n in zip(suffix, offers, strict=True)) and
         0 < sum(suffix) < sum(offers), 'missing stock draft exposure')
    return dict(dispatch=witness, expert_slots=profile['expert_slots'], short_suffix_offers=sum(suffix))


def _samples(evidence, prefix, owner, pid, host, safety):
    workers = evidence.rows(prefix+'worker.jsonl')
    need([r['phase'] for r in workers if r['phase'] != 'tick'] == ['bind', 'ready', 'panel_end', 'pre_stop'],
         'incomplete worker coverage')
    for row in workers:
        handoff.safety.worker(row['cg'], owner)
    resources = evidence.rows(prefix+'resources.jsonl')
    qwen._workers(resources, owner, pid)
    for row in resources:
        host.sample(row)
    gpu = min(r['gpu_free_mib'] for r in resources)
    available = min(r['mem_available_bytes'] for r in resources)
    peak = max(r['cg']['memory.current'] for r in resources if 'cg' in r)
    need(gpu == safety['gpu_free_min_mib'] >= 1536 and available == safety['mem_available_min'] >= 8 << 30 and
         0 < peak == safety['peak_cgroup_bytes'] <= 53 << 30 and not safety['error'],
         'worker resource minima or peak drift')
    release = evidence.rows(prefix+'release.jsonl')
    need(traces.drained(release) and release[0]['owner'] == owner, 'private worker not drained')
    for sample in release[1:]:
        host.sample(sample['memory'])
    return dict(samples=len(resources), gpu_free_mib=gpu, available_bytes=available, peak_bytes=peak)


def released(evidence, plan, label, digest, host, owners, panel_rows):
    saved, text, proof, paging = _receipts(evidence, plan, label, digest, host, owners, panel_rows)
    need(type(paging) is int and paging == 0, 'paging in worker interval')
    return saved, text, proof


def _receipts(evidence, plan, label, digest, host, owners, panel_rows):
    """Authenticate one worker. The caller must adjudicate its host paging peak."""
    prefix = 'comparison/'+label+'/'
    folder = evidence.run/prefix
    guard.owned(folder, mode=0o700, directory=True)
    need(not os.path.lexists(folder/'private.json'), 'private request residue')
    owner = handoff._owner(evidence.sealed(prefix+'owner.json'), plan['predecessor']['boot'])
    need(re.fullmatch(r'deep256-[0-9a-f]{20}\.service', owner['unit']) and owner['invocation'] not in owners,
         'unattributed or reused worker')
    owners.add(owner['invocation'])
    cfg = evidence.sealed(prefix+'config.json')
    effective = evidence.sealed(prefix+'effective.json')
    need(effective == evidence.sealed(prefix+'end.json') and effective['cmd'] == Profile.SOLO.argv(cfg) and
         effective['sha256'] == digest(plan, label, cfg) and effective['env'] == {**cfg['extra_env'], **_ENV},
         'wrong worker image or recipe')
    result = evidence.sealed(prefix+'result.json')
    safety = evidence.sealed(prefix+'safety.json')
    samples = _samples(evidence, prefix, owner, effective['pid'], host, safety)
    saved = evidence.sealed(prefix+'panel.json')
    rows = panel_rows(saved)
    journal = evidence.rows(prefix+'cases.jsonl')
    need(result['safety'] == safety and result['panel'] == guard.digest(saved) and
         result['cases'] == evidence.files[prefix+'cases.jsonl'] and
         all(a['at'] < b['at'] for a, b in zip(journal, journal[1:])) and
         down._exact([{k: v for k, v in r.items() if k != 'at'} for r in journal], rows), 'unbound worker responses')
    text = evidence.read(prefix+'engine.log', 0o600).decode()
    return saved, text, dict(resources=samples, startup_s=result['startup_s']), safety['paging_peak']


def review(evidence, plan, start, finish, digest):
    boot = start['boot']
    before, after = handoff._restored(evidence, boot)
    need(before == plan['predecessor'] and guard._time(evidence.sealed('comparison/router-closed.json')['at']),
         'stock or listener handoff drift')
    isolation.verify_pollers(evidence, 'comparison/', start['at'], finish['at'], track=guard.ENGINE)
    host = handoff._Host(evidence.sealed('comparison/paging.json'), boot, finish['elapsed'], clean=True)
    handoff._stock_release(evidence, before, host)
    owners = {before['invocation'], after['invocation']}
    arms, audits = {}, {}
    need({p.name for p in (evidence.run/'comparison').iterdir() if p.is_dir()} == set(panel.ORDER), 'unexpected workers')
    for label in panel.ORDER:
        saved, text, proof = released(evidence, plan, label, digest, host, owners, panel.rows)
        arms[label] = saved
        audits[label] = dict(native(text, panel.rows(saved), label.startswith('B')), **proof)
    result = panel.score(arms, plan['cases'], plan['spec']['long_manifest'])
    if len({a['expert_slots'] for a in audits.values()}) != 1:
        result['passed'] = False
        result['reasons'].append('expert capacity changed')
    return dict(result, evidence=audits)
