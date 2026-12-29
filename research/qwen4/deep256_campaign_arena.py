"""One fixed native arena bracket on the same weights, binary and MTP configuration."""
from pathlib import Path
import sys

import deep256_arena_native as loader
import deep256_arena_score as score
import deep256_campaign as campaign
import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_campaign_mtp as mtp
import deep256_dual_build as admission
import deep256_dual_window as window
import deep256_engine_ticket as lease
from deep256_panel import need

ORDER, rows = score.ORDER, score.rows


def _qualify(records):
    bound, layout = records[129], records[134]
    need(bound['screen'] is True and layout['screen'] is True and
         bound['expert_bytes'] == layout['layout']['bytes_per_expert'] == 1703936 and
         bound['arena_bytes'] == 10240 * bound['expert_bytes'] and
         layout['layout']['proven_tensor_ranges'] == 120 and layout['sample_experts'] == 120 and
         layout['compared_bytes'] == 120 * bound['expert_bytes'], 'arena memory or layout screen failed')


build = admission.Build(138, guard.ARENA, (137, guard.HARD, 'fcdb36dbe83c71cb4b691e5a6c70749aabd75fa6ea7d714d095f8778c4988efa'),
                        ((129, 'bdf32ab61fa063f19b495c3bf9dfdc12bab8017da6ce9866df0a3b7c84dcb5d7'),
                         (134, '6d14f9b54949c438796a477729bda2893fc00a9ed02907a1e9a4b26b5d34927e')),
                        (sys.modules[__name__], admission, window, campaign, mtp, loader, score), _qualify)
native_inputs = build.native_inputs
audit = window.Audit(sys.modules[__name__])


def full_arena(stock):
    args = stock['args']
    need(stock['extra_env'] == {} and args.count('--resident-experts') == 1 and
         '--mmap-experts' not in args and args.count('--ple-io') == 1 and
         args.index('--ple-io')+1 < len(args) and args[args.index('--ple-io')+1] == 'ram', 'wrong backing or PLE policy')
    return dict(stock, args=[arg for arg in args if arg != '--resident-experts'])


def recipe(stock, sha, bindings):
    need(bindings is None, 'unexpected case override')
    return dict(order=list(ORDER), profile='SOLO', primary='verified/h', trial=full_arena(stock),
                build_sha256=sha, arm_s=210, remaining_s=[625, 500, 355, 210], minimum_s=645)


def prepare(stock, run, fixtures):
    return recipe(stock, build.manifest(run)[1], None)


def verify(plan):
    build.verify(plan, Path(__file__).name, recipe)
    score._bindings(plan['cases'], campaign.tasks())
    args, inputs = plan['cfg']['args'], plan['inputs']
    pack = Path(args[args.index('--pack')+1])
    need(inputs[str(pack/'native_experts.txt')]['sha'] == down.PINS['native_layout'] and
         inputs[args[args.index('--native')+1]]['sha'] == '2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7', 'changed arena source or layout')


def configuration(plan, label):
    need(label in ORDER and down._exact(plan['trial'], full_arena(plan['cfg'])), 'changed arena comparison')
    return plan['trial' if label.startswith('B') else 'cfg']


def arm_digest(plan, label, cfg):
    return build.image(plan, cfg, configuration(plan, label))


def measure(*args, fixtures, label, plan):
    return mtp._measure(*args, fixtures=fixtures, manifest=plan['cases'])


def validate(saved, plan, label):
    score.validate(saved, plan['cases'])


def native(text, observed, label):
    need(label in ORDER, 'unknown arena worker')
    return loader.native(text, observed, candidate=label.startswith('B'))


def evaluate(arms, audits, plan, *, clean):
    profiles = [audits[label]['native'] for label in ORDER]
    capacity = len({p['expert_slots'] for p in profiles}) == 1
    matched = all(p['matched'] for p in profiles)
    suffix = len({(p['suffix_offered'], p['writer_suffix_offered']) for p in profiles}) == 1
    startup = {label: audits[label]['startup_s'] for label in ORDER}
    result = score.score(arms, plan['cases'], startup, timing=clean and capacity and matched and suffix)
    if not capacity:
        result['reasons'].append('GPU expert capacity changed')
    if not matched:
        result['reasons'].append('native backing or placement mismatch')
    if not suffix:
        result['reasons'].append('suffix draft exposure changed')
    return dict(result, native_match=matched, capacity_match=capacity, suffix_match=suffix)


def execute(window_state, fixtures, validate):
    return window.execute(window_state, fixtures, validate, sys.modules[__name__])


if __name__ == '__main__':
    lease.main(sys.modules[__name__])
