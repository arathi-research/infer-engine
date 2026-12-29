"""Standalone six-task economics from the two frozen #89 stock arms."""
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median

import deep256_campaign as campaign
import deep256_cta_panel as cta
import deep256_lazy_sources as sources
from deep256_panel import _json, need

_ARMS = ('A1', 'A2')
_BATCH_LIMIT = 4
_REUSE_MIN = 220000


def _seconds(value):
    # Compare exact fractions of the recorded decimal seconds, not rounded rates.
    return Fraction(str(value))


def _verdict_cost(rows):
    return sum(_seconds(r['verdict_s']) for r in rows)


def _changes(left, right):
    changed = gained = lost = 0
    for a, b in zip(left, right, strict=True):
        changed += a['answer'] != b['answer']
        gained += not a['verified'] and b['verified']
        lost += a['verified'] and not b['verified']
    return dict(answer_identity_changed=changed, verified_gained=gained, verified_lost=lost)


def _metrics(rows, verdict_cost):
    return dict(receipts=len(rows), verified=sum(r['verified'] for r in rows),
                normal_finish=sum(r['finish'] == 'stop' for r in rows),
                native_cache_hits=sum(r['native']['cache_n'] for r in rows),
                min_native_cache_hits=min(r['native']['cache_n'] for r in rows),
                native_fresh_reads=sum(r['native']['prompt_n'] for r in rows),
                median_ttft_s=median(r['ttft_s'] for r in rows),
                median_reply_wall_s=median(r['reply_s'] for r in rows),
                median_verdict_s=median(r['verdict_s'] for r in rows), verdict_s=float(verdict_cost))


def _arm(panel, cold, warm):
    cold_verdict = _verdict_cost(cold)
    warm_batch = _verdict_cost(warm)
    # Short wall starts after the auxiliary warm-up and ends after the tool.
    # Subtract all 22 whole verdicts and the full tool interval; assign the
    # entire residual to each standalone cold transfer batch, never pro-rate.
    short_overhead = max(0, _seconds(panel['wall_s']) - _seconds(panel['tool_s'])
                         - _verdict_cost(panel['cases']))
    cold_batch = cold_verdict + short_overhead
    # Long wall starts before the cold seed, and ends after emitting all six
    # sibling verdicts. Charge the seed reply and all unassigned long time once.
    seed = _seconds(panel['seed']['reply_s'])
    long_overhead = max(0, _seconds(panel['long_wall_s']) - seed - warm_batch)
    setup = seed + long_overhead
    cold_metrics = _metrics(cold, cold_verdict)
    warm_metrics = _metrics(warm, warm_batch)
    c, w = cold_metrics['verified'], warm_metrics['verified']
    changes = _changes(cold, warm)
    # n*w/(setup+n*warm_batch) >= c/cold_batch iff n*margin >= c*setup.
    margin = w*cold_batch - c*warm_batch
    break_even = 1 if c == 0 else None
    if margin > 0 and c > 0:
        repeats = c*setup / margin
        break_even = max(1, -(-repeats.numerator // repeats.denominator))
    four_cost = setup + _BATCH_LIMIT*warm_batch
    passes = (c > 0 and changes['verified_lost'] == 0
              and warm_metrics['min_native_cache_hits'] >= _REUSE_MIN
              and 10*_BATCH_LIMIT*w*cold_batch >= 11*c*four_cost)
    return dict(cold=dict(cold_metrics, short_unexplained_batch_s=float(short_overhead),
                          batch_s=float(cold_batch), verified_per_hour=float(3600*c/cold_batch)),
                warm=dict(warm_metrics, repeat_batch_s=float(warm_batch), seed_reply_s=float(seed),
                          unassigned_long_s=float(long_overhead), one_time_s=float(setup),
                          first_batch_s=float(setup+warm_batch),
                          first_batch_verified_per_hour=float(3600*w/(setup+warm_batch))),
                changes=changes, conditional_projection=dict(
                    assumption='unchanged verified counts and warm batch costs on one seed',
                    minimum_batches_to_break_even=break_even,
                    four_batch_verified_per_hour=float(3600*_BATCH_LIMIT*w/four_cost)),
                screen=passes)


def study(source: Path) -> dict:
    """Authenticate and validate every receipt; report no task or answer identifiers."""
    fingerprints = {}

    def read(path, label):
        raw = sources._read(path, label)
        fingerprints[label] = sha256(raw).hexdigest()
        return _json(raw)

    plan = read(source/'plan.json', 'direct_plan')
    need(isinstance(plan, dict) and plan.get('issue') == 89 and plan.get('track') == 'cta-engine'
         and isinstance(plan.get('spec'), dict), 'wrong warm value source plan')
    roster = campaign.tasks()
    manifest, long_manifest = plan.get('cases'), plan['spec'].get('long_manifest')
    cta._manifests(manifest, long_manifest, roster)
    panels = {arm: read(source/'comparison'/arm/'panel.json', 'direct_'+arm) for arm in _ARMS}
    conditions = {}
    for arm, panel in panels.items():
        cta._validate(panel, manifest, long_manifest, roster)
        cold, warm = panel['cases'][16:], panel['long']
        need(len(cold) == len(warm) == 6, 'incomplete transfer batch')
        conditions[arm] = (cold, warm)
    arms = {arm: _arm(panels[arm], *conditions[arm]) for arm in _ARMS}
    repeats = [arm['conditional_projection']['minimum_batches_to_break_even'] for arm in arms.values()]
    a1, a2 = (conditions[arm] for arm in _ARMS)
    return dict(arms=arms, source_sha256=fingerprints,
                stock_bracket_answer_identity_changed={
                    condition: sum(a['answer'] != b['answer'] for a, b in zip(left, right, strict=True))
                    for condition, left, right in zip(('cold', 'warm'), a1, a2, strict=True)},
                conditional_projection=dict(
                    minimum_batches_to_break_even_in_both_arms=None if None in repeats else max(repeats)),
                screen=all(arm['screen'] for arm in arms.values()))
