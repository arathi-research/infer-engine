"""One fixed-capacity ABBA bracket; no global huge-page or serving changes."""
from pathlib import Path
import sys

import deep256_campaign_arena as arena
import deep256_campaign_down as down
import deep256_campaign_exposure as exposure
import deep256_campaign_guard as guard
import deep256_campaign_project as project
import deep256_dual_build as admission
import deep256_dual_window as window
import deep256_engine_ticket as lease
import deep256_matched_loader as loader
import deep256_reclaim_review as review
from deep256_panel import need

ORDER, rows = arena.ORDER, arena.rows
measure, validate = arena.measure, arena.validate
_ORIGIN = (167, guard.PROJECT, '0fc620b3df1b9e8f0af710fccae66a1ea868c165422ce268486c4f449aed9161')


class MatchedBuild(admission.Build):
    def predecessor(self, root, *, full=False):
        owner, marker, files = super().predecessor(root)
        if full:
            result, _, _, _, proof = review.read(marker.parent, project, journal_sha256='10476cfa35e5714b6e70c4f52fe8e1cbab199218f996d2ac0f7bdc0662e5efd6',
                                                  plan_sha256='fd67fbe484942755c52f62a48caccf735cab0bb09df366c90941bd30516e1ce3')
            need(proof == '4e72f46758af98ac18f9555c03b326eb7d3848b053874fc332cc5418892347f6' and result['paging']['swap_out_pages'] == 0 and
                 result['kernel']['reconciled'], 'unverified project return')
        return owner, marker, files


def _qualify(records):
    earlier, passive, files, pair = (records[k] for k in (159, 161, 163, 165))
    need(earlier['outcome'] == 'unsafe' and earlier['timed'] is False and
         earlier['evidence_sha256'] == pair['evidence_sha256'] == loader.stop.EVIDENCE and
         earlier['host_pages'] == {'pswpout': 2814, 'pswpin': 1}, 'unrecognized previous pressure')
    need(passive['identity_stable'] is True and passive['cadence_complete'] is True and
         passive['counter_coverage'] is True and passive['passive_swap_delta_pages'] == {'pswpin': 1, 'pswpout': 0} and
         passive['thp_modes_complete'] and files['frozen_stamps_match'] and
         files['serving_ownership_unchanged'] and files['screen'] is True and
         all(a['mincore_verifiable'] for a in files['artifacts']) and
         len(files['capture']['sweeps']) == 2 and not any(r['read_bytes_delta'] for r in files['capture']['sweeps']),
         'unverified baseline or file access')
    need(pair['screen'] is True and pair['slots'] == loader.SLOTS and pair['reserve_mib'] == 2048 and
         pair['executable_sha256'] == down.PINS['helpfix'], 'unqualified loader')


build = MatchedBuild(168, guard.MATCHED, _ORIGIN,
                     ((159, '8e77672b828e185602ba5a533a98c608f94beda855f54692fc79d3f2614ed9bb'),
                         (161, '94dc8157c34fd0101e035eb37c062cbd61442a8016343ab440554f6e5f971331'),
                         (163, '4d3878589504c20ba24631f4a1dd2d2061557ed681e443fc8a9685562305db31'),
                         (165, 'd254c6aba3ffa166abacd0718c0f05c84052160119b2e3518515d6f8e3e5c3ea')),
                     (sys.modules[__name__], admission, window, arena, arena.mtp, arena.score,
                      arena.campaign, review, loader, loader.arena_native, exposure, project.edges, project.edges.baseline),
                     _qualify)
audit = window.Audit(sys.modules[__name__])


def native_inputs(run):
    src = run.parent.parent/'strata/repo/engine/src'
    return build.native_inputs(run) | {src/'core/pinned.cu', src/'program/generate.cpp'}


def recipe(stock, sha, bindings):
    need(bindings is None, 'unexpected case override')
    control, candidate = loader.pair(stock)
    return dict(order=list(ORDER), profile='SOLO', primary='verified/h', trial=candidate,
                control_sha256=guard.digest(control), build_sha256=sha, arm_s=210,
                remaining_s=[625, 500, 355, 210], minimum_s=645)


def prepare(stock, run, fixtures):
    _, record = admission.qualified(run.parent, 165, dict(build.gates)[165])
    spec = recipe(stock, build.manifest(run)[1], None)
    need(spec['control_sha256'] == record['control_sha256'] and
         guard.digest(spec['trial']) == record['candidate_sha256'], 'launch pair drift')
    return spec


def verify(plan):
    build.verify(plan, Path(__file__).name, recipe)
    arena.score._bindings(plan['cases'], arena.campaign.tasks())
    args, inputs = plan['cfg']['args'], plan['inputs']
    pack = Path(args[args.index('--pack')+1])
    src = Path(plan['cfg']['exe']).parents[2]/'repo/engine/src'
    need(inputs[str(pack/'native_experts.txt')]['sha'] == down.PINS['native_layout'] and
         inputs[str(src/'core/pinned.cu')]['sha'] == loader._ALLOCATOR and
         inputs[str(src/'program/generate.cpp')]['sha'] == loader._PROGRAM and
         inputs[args[args.index('--native')+1]]['sha'] == '2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7',
         'changed allocator, source or layout')


def configuration(plan, label):
    control, candidate = loader.pair(plan['cfg'])
    need(label in ORDER and down._exact(plan['trial'], candidate) and
         guard.digest(control) == plan['spec']['control_sha256'], 'changed matched comparison')
    return candidate if label.startswith('B') else control


def arm_digest(plan, label, cfg):
    need(plan['issue'] == 168 and plan['track'] == guard.MATCHED and
         down._exact(cfg, configuration(plan, label)) and
         plan['binary'] == plan['inputs'][cfg['exe']]['sha'] == down.PINS['helpfix'],
         'wrong matched worker or executable')
    return plan['binary']


def native(text, observed, label):
    need(label in ORDER, 'unknown matched worker')
    result = loader.native(text, observed, candidate=label.startswith('B'))
    result['suffix_by_request'] = [s[2] if s else 0 for _, s in exposure._summaries(text)]
    return result


def evaluate(arms, audits, plan, *, clean):
    exact = len({tuple(audits[k]['native']['suffix_by_request']) for k in ORDER}) == 1
    result = arena.evaluate(arms, audits, plan, clean=clean and exact)
    result['suffix_rows_match'] = exact
    if not exact:
        result['reasons'].append('per-request suffix work changed')
    return result


def execute(window_state, fixtures, validate):
    return window.execute(window_state, fixtures, validate, sys.modules[__name__])


if __name__ == '__main__':
    lease.main(sys.modules[__name__])
