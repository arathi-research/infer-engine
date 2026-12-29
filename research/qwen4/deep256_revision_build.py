"""Seal the revision panel's stock predecessor and offline control qualification."""
import hashlib
import json
import os
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_isolation import handoff
from deep256_panel import HERE, need
import deep256_repair_power as power
import deep256_repairs as repairs

ISSUE, TRACK = 113, guard.REVISION
_PRIOR_ISSUE, _PRIOR_TRACK = 95, guard.STEP
_TICKET = f'public-{_PRIOR_ISSUE}-{_PRIOR_TRACK}.ticket'
_TICKET_SHA = 'f6ff2762da92348f6c1fad102a8fa8a9c196d96ddbc960010bad63faede63c0d'
_PRIOR_FILES = {
    'plan.json': '83d42649dbac7b09326c437099d171eb3a919f5eff55f1ea34222b31a2dc7a5c',
    'verifier-step.json': 'f1e469fc0938cb8c82bc94bb7182b721f3850c10221f29ba1af937dc83ee05ca',
    'verifier-step.jsonl': '204a8183232b3fe8f383ecce446b82e5d73a01da456bfd50ee8c7a559601d92c',
    'comparison/paging.json': 'cbe1fe102a436cf71ff65b86d27783e697dd290d2a39d43e31e4b9778e8291de',
    'comparison/verified.json': 'c57f058cac38b0eacd0fff2ba91c23c534b32b4297fbb3b4afcd3bc9b8185166',
    'comparison/restored.json': '71ec66be95d04796a9c8cd72efccf9d808b1b30c923916fe2fbc396816e42b16',
    'comparison/router-after.json': '5686f8918fca2f358657c45daab538d66dd2f49a7cc71af3ec0b19fb78124942',
    'comparison/before.json': '444a4bdeecc1b0e7e13c32a9e7ced100807a8cdc8ab2987864bb18d00b62271b',
    'comparison/router-before.json': 'bff2c44b0ad3fa59b0a9115ff6c02bc3870ae1f8daf036aa4924d88a0eb45409',
    'ledger.jsonl': 'da9265119dfe201065e659ef33977f8518c7438af53cdf2b40ce067b8853c4b5',
}


def _pinned(path, sha, mode=0o400):
    guard.owned(path, mode=mode)
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == sha, 'different revision predecessor receipt')
    return raw


class _PriorEvidence(handoff._Evidence):
    def read(self, name, mode=0o400):
        return _pinned(self.run/name, _PRIOR_FILES[name], mode)


def predecessor(root, *, full=False):
    """Both callers authenticate the complete owner proof, never the prior comparison."""
    ticket = root/_TICKET
    grant = down._json(_pinned(ticket, _TICKET_SHA))
    run = Path(grant['run'])
    guard.private(run, root, _PRIOR_ISSUE)
    boot, issued = grant['boot'], grant['at']
    scope = dict(issue=_PRIOR_ISSUE, track=_PRIOR_TRACK)
    cap = guard.limit(_PRIOR_TRACK)
    need(grant['run'] == str(run) and guard._time(issued) and
         down._exact({k: grant[k] for k in (*scope, 'seconds')}, dict(scope, seconds=cap)),
         'wrong revision predecessor ticket')

    evidence = _PriorEvidence(run)
    plan = evidence.sealed('plan.json')
    before, owner = handoff._restored(evidence, boot)
    need(grant['predecessor'] == plan['predecessor'] == before and
         plan['run'] == plan['campaign'] == str(run) and plan['binary'] == down.PINS['helpfix'] and
         down._exact({k: plan[k] for k in (*scope, 'seconds')}, dict(scope, seconds=cap)),
         'wrong revision predecessor plan')
    start, finish = evidence.rows(_PRIOR_TRACK+'.jsonl')
    a, b = start['at'], finish['at']
    need(guard._time(a) and guard._time(b) and issued <= a <= issued + guard.LIFETIME - cap and
         0 < b-a <= cap and down._exact(start, evidence.sealed(_PRIOR_TRACK+'.json')) and
         down._exact(start, dict(scope, event='reserve', boot=boot, at=a, prev=guard.digest(grant),
                                 seconds=cap, plan=guard.digest(plan))) and
         down._exact(finish, dict(scope, event='finish', boot=boot, at=b, prev=guard.digest(start),
                                  elapsed=b-a, outcome='rejected', restored=True)),
         'incomplete or different revision predecessor reservation')
    paging = evidence.sealed('comparison/paging.json')
    need(paging['warning'] is True and paging['violations'] == [] and
         down._exact(paging['swap_out_pages'], 0), 'wrong rejected paging receipt')
    return owner, run/_PRIOR_TRACK, {ticket, *(run/name for name in _PRIOR_FILES)}


def _binding(run):
    guard.private(run, run.parent, ISSUE)
    predecessor(run.parent)
    control = power.manifest(HERE)
    sources = {Path(module.__file__).name: down._digest(Path(module.__file__))
               for module in (power, power.audit, repairs)}
    sources.update({f'deep256_fresh_{domain}.py': sha for domain, sha in control['source_sha256'].items()})
    sources[Path(__file__).name] = down._digest(Path(__file__))
    return dict(protocol=1, issue=ISSUE, track=TRACK, engine_sha256=down.PINS['helpfix'],
                predecessor={_TICKET: _TICKET_SHA, **_PRIOR_FILES}, control=control, source_sha256=sources,
                grader_sha256=dict(sandbox=down._digest(Path(repairs.SANDBOX.__file__)),
                                   check=down._digest(Path(repairs.CHECK['_checks_dir'])/'check.py')))


def _qualification():
    # Persist only deterministic per-domain aggregates required by the qualification.
    return {domain: dict(tasks=len(group), gold_pass_both=len(group),
                         primary_cases=sum(f.primary_count for f in group),
                         holdout_cases=sum(f.holdout_count for f in group),
                         primary_false_accepts=len(group), combined_false_accepts=0)
            for domain, group in power.suites().items()}


def build(run):
    """Run the isolated #105 controls before issuing any new grant; build no image."""
    binding = _binding(run)
    stage = run/TRACK
    need(not any(os.path.lexists(p) for p in (stage, run.parent/f'public-{ISSUE}-{TRACK}.ticket')),
         'revision build or grant already exists')
    qualified = power.study(HERE)
    expected = _qualification()
    need(qualified['screen'] is True and
         binding['control'] == {key: qualified[key] for key in binding['control']} and
         qualified['domains'].keys() == expected.keys() and
         all(qualified['domains'][domain]['screen'] is True and
             down._exact({key: qualified['domains'][domain][key] for key in metrics}, metrics)
             for domain, metrics in expected.items()), 'revision controls did not qualify')
    need(down._exact(binding, _binding(run)), 'revision build references changed during qualification')
    raw = (json.dumps(dict(binding, qualification=expected), sort_keys=True, allow_nan=False) + '\n').encode()
    stage.mkdir(mode=0o700)
    guard.owned(stage, mode=0o700, directory=True)
    path = stage/'build.json'
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400), 'wb') as out:
        os.fchmod(out.fileno(), 0o400)
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    return dict(build_sha256=hashlib.sha256(raw).hexdigest(), stock_sha256=binding['engine_sha256'])


def manifest(run):
    """Revalidate the sealed inputs, without grading again or selecting an image."""
    expected = dict(_binding(run), qualification=_qualification())
    stage = run/TRACK
    guard.owned(stage, mode=0o700, directory=True)
    path = stage/'build.json'
    need(guard.owned(path, mode=0o400).st_size <= 16 << 10, 'oversized revision build receipt')
    raw = path.read_bytes()
    saved = down._json(raw)
    need(down._exact(saved, expected), 'revision build or qualification changed')
    return saved, hashlib.sha256(raw).hexdigest()
