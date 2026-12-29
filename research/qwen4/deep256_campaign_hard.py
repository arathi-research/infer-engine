"""One stock ticket for two mirrored harder-repair starts. No model or preset change."""
from pathlib import Path
import sys

import deep256_campaign as campaign
import deep256_campaign_guard as guard
import deep256_dual_build as admission
import deep256_dual_window as window
import deep256_engine_ticket as lease
import deep256_hard_controls as controls
import deep256_hard_panel as panel
import deep256_hard_score as score
from deep256_panel import HERE, need
import deep256_public_probes as probes
import deep256_revision_evidence as stock

ORDER, rows = panel.ORDER, panel.rows
_REGRESSION = '990d20897f8f4c20b4dd6a43c5acf86bb7a2cc48a3bf0b3653a033d25ac91a0c'


def regression():
    # The sole previous loss in public 131. Bind the actual prompt, not a row number.
    candidates = [t.name for t in campaign.tasks()[:16] if guard.digest([t.name, t.prompt]) == _REGRESSION]
    need(len(candidates) == 1, 'historical regression changed')
    return candidates[0]


def _qualify(records):
    panel_plan = controls.manifest(HERE)
    probe_plan = probes.manifest(HERE)
    need(records[130]['screen'] is True and records[130]['gold_pass_both'] == 12 and
         all(records[130][k] == v for k, v in panel_plan.items()) and
         records[131]['distinct_previous_losses'] == 1 and
         records[133]['gold_pass'] == 12 and all(records[133][k] == v for k, v in probe_plan.items()) and
         all(records[135][k] == v for k, v in panel_plan.items()), 'unqualified or changed hard controls')


build = admission.Build(137, guard.HARD, admission.REVISION_RETURN,
                        ((130, 'ee67002a6a3dcec3cff162ea2be469a6b6e8e6eb3f159d610baea14b5c3190e7'),
                         (131, 'f40564cd473bea4e4c024d0f928ef8a17c31dea2b6033ad153bcd88d1e10d6d2'),
                         (133, '810d3536d362d39c006e2df4c22ef036900a4e79b3f8aaaaa921c200bfe4d229'),
                         (135, 'ea783c29e59f3f88cf0122373096105df1bf1afe0170b77632f75091e5ebbcb3')),
                        (sys.modules[__name__], admission, window, campaign, panel, controls, score,
                         probes, stock, panel.audit, panel.revision, panel.writer), _qualify)
native_inputs = build.native_inputs
audit = window.Audit(sys.modules[__name__])


def recipe(cfg, sha, bindings):
    need(not cfg['extra_env'] and bindings['regression'][0]['name'] == regression(),
         'wrong environment or historical regression')
    return dict(order=list(ORDER), profile='SOLO', primary='fresh', secondary='insured',
                build_sha256=sha, bindings=bindings, bindings_sha256=guard.digest(bindings),
                arm_s=300, remaining_s=[575, 300], minimum_s=595)


def prepare(stock_cfg, run, fixtures):
    return recipe(stock_cfg, build.manifest(run)[1], panel.manifest(fixtures, regression()))


def verify(plan):
    build.verify(plan, Path(__file__).name, recipe)
    score.validate_bindings(plan['spec']['bindings'], plan['cases'])


def configuration(plan, label):
    need(label in ORDER and plan['cfg'] == plan['trial'], 'not a fresh stock worker')
    return plan['cfg']


def arm_digest(plan, label, cfg):
    return build.image(plan, cfg, configuration(plan, label))


def measure(*args, fixtures, label, plan):
    return panel.measure(*args, fixtures=fixtures, bindings=plan['spec']['bindings'], label=label, cases=plan['cases'])


def validate(saved, plan, label):
    need(saved['label'] == label, 'worker order changed')
    score.validate(saved, plan['spec']['bindings'], plan['cases'])


def native(text, observed, label):
    need(label in ORDER, 'unknown hard worker')
    return stock.native(text, observed)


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
