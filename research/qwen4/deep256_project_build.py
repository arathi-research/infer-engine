"""One independent coding ticket after the authenticated stop, not an arena retry."""
from pathlib import Path

import deep256_arena_stop as stop
import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_dual_build as admission
from deep256_isolation import handoff
from deep256_panel import need

ORIGIN = (138, guard.ARENA, '23ea70ea44c33b4c691b7d56d7517904aced05d8801b9e1a29d77f423eadbd4d')


def _previous(evidence, grant):
    plan = evidence.sealed('plan.json')
    track = guard.ARENA
    need(grant['run'] == str(evidence.run) and grant['track'] == track and grant['issue'] == 138 and
         guard.digest(plan) == stop.PLAN and plan['run'] == grant['run'] and
         plan['binary'] == down.PINS['helpfix'] and guard.digest(plan['cfg']) == admission._STOCK,
         'unrecognized stopped predecessor')
    start, finish = evidence.rows(track+'.jsonl')
    stop._stop(start, finish, grant, evidence.sealed(track+'.json'), stop.PLAN)
    before, after = handoff._restored(evidence, grant['boot'])
    need(before == grant['predecessor'] == plan['predecessor'], 'predecessor identity drift')
    paging = evidence.sealed('comparison/paging.json')
    stop._Outbound(paging, grant['boot'], finish['elapsed'])
    need((paging['swap_in_pages'], paging['swap_out_pages']) == (1, 2814), 'different host incident')
    return after


class ProjectBuild(admission.Build):
    """Only the published stop may anchor this independent, stock-only study."""

    def predecessor(self, root, *, full=False):
        need((self.ISSUE, self.TRACK, self.origin) == (167, guard.PROJECT, ORIGIN), 'wrong return scope')
        issue, track, expected = self.origin
        ticket = root/f'public-{issue}-{track}.ticket'
        bound = handoff._Evidence(root)
        grant = bound.sealed(ticket.name)
        run = Path(grant['run'])
        guard.private(run, root, issue)
        evidence = handoff._Evidence(run)
        owner = _previous(evidence, grant)
        need(guard.digest({**bound.files, **evidence.files}) == expected, 'different stop handback')
        if full:
            # Reopen the complete 62-file diagnostic at admission. This only proves
            # the original return; it cannot change the prior journal or award timing.
            result, _, _ = stop.read(run)
            need(result['outcome'] == 'unsafe' and result['evidence_sha256'] == stop.EVIDENCE and
                 not result['timing'] and not result['passed'], 'unexpected stopped evidence')
        return owner, run/track, {ticket, *(run/name for name in evidence.files)}
