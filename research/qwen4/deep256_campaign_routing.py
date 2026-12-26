"""Replay a frozen feedback rule, never the model or an interrupted generation.

RUN/sources.json names the reviewed composition (issue, run, evidence) and
maps writer1, A1, B and A2 to file SHA-256s under files. Supply the published
canonical digest of [evidence, files] independently of those private paths.
"""
import hashlib

import deep256_campaign as campaign
import deep256_campaign_combined as combined
import deep256_campaign_effort as effort
import deep256_campaign_guard as guard
import deep256_campaign_overlap as overlap
import deep256_campaign_remainder as remainder
import deep256_campaign_route as route
import deep256_campaign_stability as stability
import deep256_panel as panel
from deep256_panel import need


def _index(run, root, anchor):
    need({p.name for p in run.iterdir()} == {'sources.json'}, 'routing run already used')
    source = combined._sealed(run/'sources.json')
    files = source['files']
    need(set(files) == {'writer1', *overlap.ARMS} and guard.digest([source['evidence'], files]) == anchor,
         'unmatched routing inputs')
    prior = root/source['run']
    guard.private(prior, root, source['issue'])
    report = combined._sealed(prior/'offline.json', source['evidence'])
    need(report['track'] == 'combined' and report['issue'] == source['issue'] and
         report['measured'] is False and report['deployment'] is False and
         {'effort', 'cpu-overlap'} <= set(report['attempts']), 'not a reviewed composition')
    rows = combined._sealed(prior/'sources.json')
    combined._bindings(rows)
    selected = {}
    for row in rows:
        track = row['track']
        if track not in ('effort', 'cpu-overlap'):
            continue
        public = report['singles'][track]
        need(public['profile'] == 'SOLO' and all(public[k] == row[k] for k in
             ('issue', 'pr', 'head', 'code', 'evidence')), 'different serving evidence')
        folder = root/row['run']
        guard.private(folder, root, row['issue'])
        selected[track] = folder
    return report, files, selected


def _plan(folder, track, report, manifest, fixtures):
    plan = combined._sealed(folder/'plan.json')
    public = report['singles'][track]
    need(plan['track'] == track and plan['issue'] == public['issue'] and plan['commit'] == public['code']
         and plan['run'] == str(folder) and plan['profile'] == 'SOLO' and plan['seed'] == 173
         and plan['trial'] == plan['cfg'] and plan['argv'] == plan['stock_argv']
         and guard.digest([plan['binary'], plan['cfg'], plan['controls'], plan['independent']]) == report['controls']
         and plan['cases'] == manifest and plan['fixtures'] == fixtures.digest, 'unmatched source plan')
    handler = effort if track == 'effort' else overlap
    need(plan['spec'] == handler.prepare(folder, track, fixtures), 'changed serving workload')
    return plan


def _journal(path, digest):
    raw = remainder._read(path, journal=True)
    need(raw.endswith(b'\n') and hashlib.sha256(raw).hexdigest() == digest, 'incomplete or changed writer journal')
    return [panel._json(line) for line in raw.splitlines()]


def analyze(run, root, anchor, fixtures):
    # The published input digest authenticates the bytes we parse, including
    # the partial A2 suffix boundary. No reliance on a live boot or active lease.
    report, files, folders = _index(run, root, anchor)
    manifest = campaign.manifest(fixtures)
    need(guard.digest(manifest) == report['workload']['manifest'], 'changed coding manifest')
    writer = _plan(folders['effort'], 'effort', report, manifest, fixtures)
    grading = _plan(folders['cpu-overlap'], 'cpu-overlap', report, manifest, fixtures)
    need(writer['argv'] == grading['argv'], 'different serving recipes')
    journal = _journal(folders['effort']/'comparison/writer1/cases.jsonl', files['writer1'])
    warm = manifest[0]
    need(journal and journal[0].get('prompt') == warm['render'] and journal[0].get('n') == warm['n'],
         'changed warm-up render')
    panels = {label: combined._sealed(folders['cpu-overlap']/'comparison'/label/'panel.json', files[label])
              for label in overlap.ARMS}
    decision = combined._sealed(folders['cpu-overlap']/'decision.json', report['singles']['cpu-overlap']['evidence'])
    need(decision['plan'] == guard.digest(grading) and decision['deployment'] is False and
         guard.digest(overlap.decide(list(panels.values()))) == guard.digest(decision['result']),
         'unreproducible control bracket')
    policy = route.analyze(journal, writer['spec'])
    controls = stability.analyze(journal[1:23], panels, manifest)
    return dict(source_digest=anchor, policy=policy, controls=controls,
                screen=policy['screen'] and controls['stable'], measured=False,
                charged_s=0, started_workers=0, deployment=False)
