"""Bind a stock-only ticket to the actual return and the qualified offline inputs."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_campaign_profile import Profile
import deep256_engine_ticket as lease
from deep256_isolation import handoff
from deep256_matrix_shapes import write
from deep256_panel import need
import deep256_repairs as repairs

# Covers the grant, plan, reservation witness, journal, owners, verified restart,
# router generations and paging receipt. The previous timing outcome is not inherited.
REVISION_RETURN = (113, guard.REVISION, '99cdccffc6378c1a9f09e6ebf3d15e0b715e7cf87bdfb05a896b8718a80fd7f0')
_STOCK = '12c345891b768e1ed3a6f5e072d8eab6e730149917e0af8b8fae1ed86cc52070'


def reservation(evidence, plan, grant, *, outcome):
    issue, track, boot = grant['issue'], grant['track'], grant['boot']
    cap = guard.limit(track)
    start, finish = evidence.rows(track+'.jsonl')
    a, b = start['at'], finish['at']
    need(outcome in ('completed', 'rejected') and guard._time(a) and guard._time(b) and
         guard._time(grant['at']) and grant['at'] <= a <= grant['at'] + guard.LIFETIME - cap and
         0 < b-a <= cap and down._exact(start, evidence.sealed(track+'.json')) and
         down._exact(start, dict(event='reserve', issue=issue, track=track, boot=boot, at=a,
                                 prev=guard.digest(grant), seconds=cap, plan=guard.digest(plan))) and
         down._exact(finish, dict(event='finish', issue=issue, track=track, boot=boot, at=b,
                                  prev=guard.digest(start), elapsed=b-a, outcome=outcome, restored=True)),
         'unverified reservation or return')
    return start, finish


def prior(root, origin):
    issue, track, expected = origin
    ticket = root/f'public-{issue}-{track}.ticket'
    guard.owned(ticket, mode=0o400)
    raw = ticket.read_bytes()
    grant = down._json(raw)
    run = Path(grant['run'])
    guard.private(run, root, issue)
    evidence = handoff._Evidence(run)
    plan = evidence.sealed('plan.json')
    before, after = handoff._restored(evidence, grant['boot'])
    need(grant['issue'] == plan['issue'] == issue and grant['track'] == plan['track'] == track and
         grant['seconds'] == plan['seconds'] == guard.limit(track) and
         grant['run'] == plan['run'] == plan['campaign'] == str(run) and
         grant['predecessor'] == plan['predecessor'] == before and
         plan['binary'] == down.PINS['helpfix'] and guard.digest(plan['cfg']) == _STOCK,
         'wrong prior ticket, image or worker')
    paging = evidence.sealed('comparison/paging.json')
    outcome = 'rejected' if paging['warning'] else 'completed'
    _, finish = reservation(evidence, plan, grant, outcome=outcome)
    handoff._Host(paging, grant['boot'], finish['elapsed'], clean=outcome == 'completed')
    files = {ticket.name: hashlib.sha256(raw).hexdigest(), **evidence.files}
    need(guard.digest(files) == expected, 'different prior handback')
    return after, run/track, {ticket, *(run/name for name in evidence.files)}


def qualified(root, issue, sha):
    """Use a measured aggregate, not a local re-creation or an arbitrary last run."""
    matches = []
    for path in root.glob(f'public-{issue}-????????/comparison.json'):
        guard.private(path.parent, root, issue)
        need(guard.owned(path, mode=0o400).st_size <= 1 << 20, 'oversized prerequisite')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == sha:
            matches.append((path, down._json(data)))
    need(len(matches) == 1, 'missing or duplicated measured prerequisite')
    return matches[0]


@dataclass(frozen=True)
class Build:
    ISSUE: int
    TRACK: str
    origin: tuple
    gates: tuple
    modules: tuple
    qualify: object

    def predecessor(self, root, *, full=False):
        return prior(root, self.origin)

    def _controls(self, root):
        witnesses = {issue: qualified(root, issue, sha) for issue, sha in self.gates}
        self.qualify({issue: row for issue, (_, row) in witnesses.items()})
        return {p for p, _ in witnesses.values()}

    def native_inputs(self, run):
        _, _, files = self.predecessor(run.parent)
        return {lease.ticket(run, self), *files, *self._controls(run.parent)}

    def _binding(self, run):
        guard.private(run, run.parent, self.ISSUE)
        self.predecessor(run.parent)
        self._controls(run.parent)
        paths = (Path(__file__), Path(repairs.__file__), *(Path(m.__file__) for m in self.modules))
        sources = {p.name: down._digest(p) for p in paths}
        sources['repair_checks/check.py'] = down._digest(Path(repairs.CHECK['_checks_dir'])/'check.py')
        sources['../../scripts/quality_sandbox.py'] = down._digest(Path(repairs.SANDBOX.__file__))
        return dict(issue=self.ISSUE, track=self.TRACK, engine_sha256=down.PINS['helpfix'],
                    predecessor_sha256=self.origin[2], gates=self.gates, source_sha256=sources)

    def build(self, run):
        receipt = self._binding(run)
        stage = run/self.TRACK
        need(not os.path.lexists(lease.ticket(run, self)), 'ticket already issued')
        stage.mkdir(mode=0o700)
        path = stage/'build.json'
        write(path, (json.dumps(receipt, sort_keys=True, allow_nan=False)+'\n').encode())
        return dict(build_sha256=down._digest(path), stock_sha256=receipt['engine_sha256'])

    def manifest(self, run):
        guard.owned(run/self.TRACK, directory=True, mode=0o700)
        path = run/self.TRACK/'build.json'
        need(guard.owned(path, mode=0o400).st_size <= 16 << 10, 'oversized build receipt')
        raw = path.read_bytes()
        receipt = down._json(raw)
        need(down._exact(receipt, self._binding(run)), 'different study, source or gate')
        return receipt, hashlib.sha256(raw).hexdigest()

    def verify(self, plan, driver_name, recipe):
        run = Path(plan['run'])
        grant = lease.permit(run, self)
        receipt, sha = self.manifest(run)
        cfg, inputs = plan['cfg'], plan['inputs']
        spec = recipe(cfg, sha, plan['spec'].get('bindings'))
        trial = spec.get('trial', cfg)
        roots = [Path(p).parent for p in inputs if p.endswith('/'+driver_name)]
        need(len(roots) == 1 and roots[0].is_absolute(), 'ambiguous campaign source')
        root = roots[0]
        for name, value in receipt['source_sha256'].items():
            path = root.parents[1]/'scripts/quality_sandbox.py' if name.startswith('../') else root/name
            need(inputs.get(str(path), {}).get('sha') == value, 'unbound campaign source or grader')
        need(all(inputs.get(str(p), {}).get('sha') == down._digest(p) for p in self.native_inputs(run)),
             'unbound admission input')
        need(plan['issue'] == self.ISSUE and plan['track'] == self.TRACK and plan['campaign'] == str(run) and
             plan['seconds'] == guard.limit(self.TRACK) == 900 and plan['recovery'] == guard.RESERVE == 180 and
             'after_paging' not in plan and down._exact(plan['predecessor'], grant['predecessor']) and
             plan['profile'] == 'SOLO' and plan['seed'] == 173 and not cfg['extra_env'] and
             guard.digest(cfg) == _STOCK and plan['binary'] == inputs[cfg['exe']]['sha'] == receipt['engine_sha256'] and
             plan['stock_argv'] == Profile.SOLO.argv(cfg) and plan['argv'] == Profile.SOLO.argv(trial) and
             down._exact(plan['trial'], trial) and down._exact(plan['spec'], spec) and
             plan['minimum_s'] == spec['minimum_s'] and plan['arm_s'] == spec['arm_s'] and
             grant['build_sha256'] == sha == inputs[str(run/self.TRACK/'build.json')]['sha'],
             'changed campaign grant, engine, configuration or schedule')

    def image(self, plan, cfg, expected):
        need(plan['issue'] == self.ISSUE and plan['track'] == self.TRACK and cfg['extra_env'] == {} and
             down._exact(cfg, expected) and plan['binary'] == plan['inputs'][cfg['exe']]['sha'] == down.PINS['helpfix'],
             'wrong campaign worker or executable')
        return plan['binary']
