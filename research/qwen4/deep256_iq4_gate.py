"""Epoch 59: device unpack timing is independent of CPU serving eligibility."""
import math
import re
from statistics import median

from deep256_panel import digest, need


def device(data):
    need(data['sm'] == 86 and data['stock_and_candidate_exact_vs_scalar'] is True
         and data['selectors_per_half'] == 65536 and data['mixed_words'] == 1000000
         and data['mt19937_seed'] == 57 and data['words_per_thread'] == 4
         and data['threads_per_launch'] == 262144 and data['warmup_launches_per_kernel'] == 32
         and data['brackets'] == 12 and data['launches_per_sample'] == 128, 'device parity or geometry drift')
    samples = [data[k] for k in ('a1_ms', 'b_ms', 'a2_ms')]
    need(all(len(arm) == 12 and all(math.isfinite(x) and x > 0 for x in arm) for arm in samples),
         'invalid CUDA events')
    times = [1000 * median(arm) / data['launches_per_sample'] for arm in samples]
    return dict(median_us=times, passed=times[1] <= .95 * min(times[0], times[2]),
                wins=sum(b < min(a, c) for a, b, c in zip(*samples)))


def exposure(log, count):
    # The first decode belongs to warmup. Published counts are rounded to hundredths;
    # require a gap greater than one rounding unit to infer a multi-token expert job.
    rows = re.findall(r'^strata decode timing: .*?per layer-window: CPU experts ([\d.]+) '
                      r'\(([\d.]+) entries\)', log, re.M)
    need(len(rows) == count + 1, 'incomplete expert counters')
    return sum(round(100 * float(entries)) > round(100 * float(jobs)) + 1 for jobs, entries in rows[1:])


def summary(calls, observed):
    need(len(calls) == len({r['name'] for r in calls}) == 8, 'incomplete coding panel')
    keys = ('name', 'prompt', 'n', 'cached', 'answer', 'end', 'out', 'ok')
    return dict(signature=digest([[r[k] for k in keys] for r in calls]),
                solved=sum(r['ok'] for r in calls), multi_job_requests=observed,
                wall_s=median(r['seconds'] for r in calls),
                decode_tps=median(r['wall_decode_tps'] for r in calls),
                prefill_tps=median(r['prompt_tps'] for r in calls),
                ttft_s=median(r['ttft_s'] for r in calls))


def serving(arms):
    a, b, c = arms
    reasons = []
    if len({r['signature'] for r in arms}) != 1:
        reasons.append('workload, cache, answer or verdict drift')
    if not all(r['multi_job_requests'] for r in arms):
        reasons.append('multi-token CPU expert exposure not confirmed')
    if not b['solved'] or b['solved'] < max(a['solved'], c['solved']):
        reasons.append('no verified repairs or quality loss')
    if b['wall_s'] > .97 * min(a['wall_s'], c['wall_s']):
        reasons.append('below 3% wall-time threshold')
    return dict(passed=not reasons, reasons=reasons, arms=arms)
