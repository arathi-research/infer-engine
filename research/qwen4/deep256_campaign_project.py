"""One stock-only bracket comparing full and dependency-selected cold repairs."""
from pathlib import Path
import sys

import deep256_campaign as campaign
import deep256_campaign_guard as guard
import deep256_campaign_hard as historical
import deep256_dual_build as admission
import deep256_dual_window as window
import deep256_engine_ticket as lease
from deep256_panel import HERE, digest, need
import deep256_project_build as source
import deep256_project_controls as controls
import deep256_project_panel as panel
import deep256_project_score as score
import deep256_reclaim_edges as edges
import deep256_reclaim_review as review

ORDER, rows = panel.ORDER, panel.rows


def _qualify(records):
    previous, passive, selector, suite, costs = (records[k] for k in (159, 161, 162, 164, 166))
    need(previous['outcome'] == 'unsafe' and previous['timed'] is False and
         previous['evidence_sha256'] == source.stop.EVIDENCE and
         previous['host_pages'] == {'pswpout': 2814, 'pswpin': 1}, 'wrong reviewed stop')
    need(passive['identity_stable'] is True and passive['cadence_complete'] is True and
         passive['counter_coverage'] is True and passive['passive_swap_delta_pages'] == {'pswpin': 1, 'pswpout': 0},
         'unverified passive baseline')
    manifest = controls.manifest(HERE)
    need(selector['screen'] is True and suite['screen'] is True and
         suite['gold_pass_both'] == suite['exact_contexts'] == 12 and
         all(costs[k] == suite[k] == v for k, v in manifest.items()) and
         all(costs['domains'][key]['coverage'] for key in panel.DOMAINS[:-1]),
         'unqualified project inputs')


build = source.ProjectBuild(167, guard.PROJECT, source.ORIGIN,
                        ((159, '8e77672b828e185602ba5a533a98c608f94beda855f54692fc79d3f2614ed9bb'),
                         (161, '94dc8157c34fd0101e035eb37c062cbd61442a8016343ab440554f6e5f971331'),
                         (162, 'eee77c8082b21f68b1e1aad6a65b71ab3c898ee04ac406314f7b804b714b079a'),
                         (164, '9b9eb3d986f380be7d3c58ee1eacb1cbd1b58f63141ac48814c502c12827bb69'),
                         (166, '0506a0e4b0c29900b88605636fe808dc6db0429e2b28c53fd88b6fd3767553bf')),
                        (sys.modules[__name__], source, admission, window, campaign, panel, controls, score,
                         controls.library, controls.telemetry, controls.closure, controls.power, panel.costs,
                         panel.hard, panel.mtp, panel.audit, historical, historical.stock, panel.costs.writer,
                         panel.costs.revision, panel.costs.revision_panel, edges, edges.baseline, review), _qualify)
native_inputs = build.native_inputs
audit = window.Audit(sys.modules[__name__])


def recipe(stock, sha, bindings):
    need(not stock['extra_env'] and bindings['regression'][0]['name'] == historical.regression(),
         'wrong environment or regression control')
    return dict(order=list(ORDER), profile='SOLO', primary='selected', secondary='local',
                build_sha256=sha, bindings=bindings, bindings_sha256=guard.digest(bindings),
                arm_s=300, remaining_s=[575, 300], minimum_s=595)


def prepare(stock, run, fixtures):
    bindings = panel.manifest(fixtures)
    _, costs = admission.qualified(run.parent, 166, dict(build.gates)[166])
    selected = {k: bindings[k] for k in panel.DOMAINS[:-1]}
    need(costs['tokenizer_sha256'] == fixtures.digest and costs['bindings_sha256'] == digest(selected),
         'pristine project render changed')
    return recipe(stock, build.manifest(run)[1], bindings)


def verify(plan):
    build.verify(plan, Path(__file__).name, recipe)
    score.validate_bindings(plan['spec']['bindings'], plan['cases'])


def configuration(plan, label):
    need(label in ORDER and plan['cfg'] == plan['trial'], 'not the original stock worker')
    return plan['cfg']


def arm_digest(plan, label, cfg):
    return build.image(plan, cfg, configuration(plan, label))


def measure(*args, fixtures, label, plan):
    return panel.measure(*args, fixtures=fixtures, bindings=plan['spec']['bindings'], label=label, cases=plan['cases'])


def validate(saved, plan, label):
    need(saved['label'] == label, 'worker order changed')
    score.validate(saved, plan['spec']['bindings'], plan['cases'])


def native(text, observed, label):
    need(label in ORDER, 'unknown project worker')
    return historical.stock.native(text, observed)


def evaluate(arms, audits, plan, *, clean):
    capacity = len({audits[k]['native']['expert_slots'] for k in ORDER}) == 1
    controls_match = all(arms['S1']['rows'][i]['answer'] == arms['S2']['rows'][i]['answer'] for i in (0, -1))
    timing = clean and capacity and controls_match
    result = score.score(arms, plan['spec']['bindings'], plan['cases'], timing=timing)
    return dict(result, timing=timing, capacity_match=capacity)


def execute(window_state, fixtures, validate):
    return window.execute(window_state, fixtures, validate, sys.modules[__name__])


if __name__ == '__main__':
    lease.main(sys.modules[__name__])
