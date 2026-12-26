#!/usr/bin/env python3
"""Reduce released private deep256 arms only. No campaign imports, probes or live polling."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from statistics import median


FILES = ('safety.json', 'release.jsonl', 'config.json', 'resources.jsonl', 'requests.jsonl', 'engine.log', 'result.json')
DEVICE = ('gpu_util_pct', 'sm_mhz', 'memory_mhz', 'power_w', 'temperature_c')
TIMERS = ('DECODE_TIMING', 'PREFILL_TIMING', 'DRAFT_TIMING', 'COMMIT_TIMING', 'VERIFY_PROFILE',
          'SPEC_DEPTH', 'SELECT_TWO_PASS_CHECK')
SUMMARY = ('passed_cases', 'total_cases', 'solved', 'median_verified_wall_s', 'sustained_count',
           'code_decode_tps', 'prose_decode_tps', 'cold_4k_ttft_s', 'cold_32k_ttft_s', 'cold_128k_ttft_s',
           'cached_ttft_s', 'continuation_240k_wall_s', 'continuation_240k_decode_tps')


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def released(arm):
    # The monitor closes safety before stopping the unit. Neither safety alone nor
    # the campaign's outer release proves that this private generation drained.
    safety, release = arm / 'safety.json', arm / 'release.jsonl'
    if not (safety.is_file(follow_symlinks=False) and safety.stat().st_mode & 0o777 == 0o400
            and release.is_file(follow_symlinks=False)):
        return False
    return drained(rows(release))


def drained(records):
    """Check the terminal drain in either a live journal or an authenticated snapshot."""
    try:
        stop, *samples = records
        if not stop['owner']['invocation'] or not stop['stopped'] or len(samples) < 10:
            return False
        return all(s['count'] == count and s['drained'] is True and s['gpu'] == [] and s['sockets'] == []
                   and s['unit']['ActiveState'] == 'inactive' and not s['unit']['ControlGroup']
                   and s['paging']['violations'] == [] and s['memory']['mem_available_bytes'] >= 52 << 30
                   for count, s in enumerate(samples[-10:], 1))
    except (ValueError, KeyError, TypeError):  # incomplete release line, or no usable evidence
        return False


def signature(arm):
    stamps = []
    for name in FILES:
        try:
            s = (arm / name).lstat()
        except FileNotFoundError:
            stamps.append(None)
            continue
        if not stat.S_ISREG(s.st_mode) or (name.endswith('.json') and stat.S_IMODE(s.st_mode) != 0o400):
            return None  # result.json is created after release and sealed only on close
        stamps.append((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns))
    # Invalidate prior reductions after a parser change, even on immutable inputs.
    return hashlib.sha256(repr((Path(__file__).stat().st_mtime_ns, stamps)).encode()).hexdigest()


def ratio(n, d):
    return round(n / d, 6) if d else None


def number(v):
    return type(v) in (float, int) and math.isfinite(v)


class Intervals:
    """Deltas across adjacent samples only; no charges for pre-existing counters."""
    def __init__(self):
        self.totals = Counter()
        self.threads = Counter()
        self.device = Counter()
        self.samples = self.device_n = self.cpu_intervals = self.resets = 0
        self.cpu_wall = 0.

    def observe(self, previous, row):
        self.samples += 1
        fields = row['device'].split(',')
        if len(fields) == len(DEVICE) and all(re.fullmatch(r'\s*\d+(?:\.\d+)?\s*', x) for x in fields):
            self.device.update(zip_dict(DEVICE, fields))
            self.device_n += 1
        if not previous:
            return
        elapsed = row['monotonic'] - previous['monotonic']
        if elapsed <= 0:
            raise ValueError('non-monotonic resource clock')
        old = {p['pid']: p for p in previous.get('cpu', ())}
        observed = False
        for process in row.get('cpu', ()):
            pid = process['pid']
            if pid not in old:
                continue
            before = old[pid]
            delta = {k: process[k] - before[k] for k in ('ticks', 'major', 'minor', 'read', 'written')}
            if min(delta.values()) < 0:
                self.resets += 1
                continue
            observed = True
            self.totals.update(delta)
            for tid, ticks in process['threads'].items():
                prior = before['threads'].get(tid)
                if prior is not None and ticks > prior:
                    self.threads[pid, int(tid)] += ticks - prior
        if observed:
            self.cpu_wall += elapsed
            self.cpu_intervals += 1

    def summary(self):
        cpu = None
        if self.cpu_intervals:
            t = self.totals
            cpu = dict(intervals=self.cpu_intervals, covered_s=round(self.cpu_wall, 3), ticks=t['ticks'],
                       ticks_per_s=ratio(t['ticks'], self.cpu_wall), read_bytes=t['read'], written_bytes=t['written'],
                       major_faults=t['major'], minor_faults=t['minor'], active_threads=len(self.threads),
                       hot_threads=[dict(pid=p, tid=i, ticks=n) for (p, i), n in self.threads.most_common(5)])
        means = {k: round(v / self.device_n, 2) for k, v in self.device.items()} if self.device_n >= 2 else None
        return dict(samples=self.samples, device_samples=self.device_n, device_sample_mean=means,
                    cpu=cpu, counter_resets=self.resets)


def resource_summary(arm, requests):
    whole, during = Intervals(), Intervals()
    previous = first = None
    max_gap = 0.
    peaks = {}
    i = 0
    for row in rows(arm / 'resources.jsonl'):
        if first is None:
            first = row['monotonic']
        whole.observe(previous, row)
        if previous:
            max_gap = max(max_gap, row['monotonic'] - previous['monotonic'])
        for key in ('memory.current', 'memory.swap.current'):
            if key in row.get('cg', {}):
                peaks[key] = max(peaks.get(key, 0), row['cg'][key])
        for p in row.get('cpu', ()):
            for k in ('VmRSS', 'RssAnon', 'RssFile', 'VmPin', 'VmLck'):
                if k in p['rss_kib']:
                    peaks[k + '_kib'] = max(peaks.get(k + '_kib', 0), p['rss_kib'][k])
        # Request receipt time is just after SSE closes. Use only pairs wholly
        # inside one estimated request, not intervals crossing an idle gap.
        while i < len(requests) and requests[i]['at'] < row['at']:
            i += 1
        if i < len(requests):
            start = requests[i]['at'] - requests[i]['wall_s']
            if row['at'] >= start:
                during.observe(previous if previous and previous['at'] >= start else None, row)
        previous = row
    return dict(whole_arm=whole.summary(), estimated_request_windows=during.summary(), peaks=peaks,
                span_s=round(previous['monotonic'] - first, 3) if previous else None, max_gap_s=round(max_gap, 3))


def request_summary(requests):
    buckets = defaultdict(list)
    for row in requests:
        p, c = row['prompt_tokens'], row.get('cached_tokens')
        t = row['timings']
        if (type(c) is not int or not 0 <= c <= p or t.get('cache_n', c) != c
                or t.get('prompt_n', p-c) != p-c):
            continue
        buckets['warm' if c else 'cold'].append(row)
    out = dict(requests=len(requests), unknown_cache_requests=len(requests) - sum(map(len, buckets.values())))
    for key, group in buckets.items():
        prompt = sum(r['prompt_tokens'] for r in group)
        cached = sum(r['cached_tokens'] for r in group)
        accepted = proposed = reports = 0
        for row in group:
            t = row['timings']
            a, n = t.get('draft_n_accepted'), t.get('draft_n')
            if type(a) is int and type(n) is int and 0 <= a <= n:
                accepted += a
                proposed += n
                reports += 1
        out[key] = dict(requests=len(group), prompt_tokens=prompt, cached_tokens=cached, fresh_tokens=prompt-cached,
                        cache_fraction=ratio(cached, prompt), completion_tokens=sum(r['completion_tokens'] for r in group),
                        length_stops=sum(r['finish'] == 'length' for r in group),
                        wall_s=round(sum(r['wall_s'] for r in group), 4),
                        median_ttft_s=round(median(r['ttft_s'] for r in group), 4), draft_reports=reports,
                        drafts=proposed, accepted=accepted, draft_acceptance=ratio(accepted, proposed))
    return out


# Restrict every stage label to known engine vocabulary. No arbitrary log text
# (including startup command lines) can be serialized in the report.
PREFILL = ('embed+steps|hc read|gdn|qsa proj|qsa indexer|qsa select|qsa attn|router+shared|host grouping|gather|'
           'wait copy|dequant|gemm gate/up|gemm down|combine|ple|kv stage|gdn conv+gates|gdn recurrence|gdn out proj|'
           'hc write|hc read: down+silu|hc read: up|hc read: inject|hc read: mix|qsa: indexer gemms|'
           'qsa: norm/rope/kv append/q prep').split('|')
VERIFY = ('hc-read0|q8+qkv/q-idx gemv|conv|ab|z|rec|q8+kv-idx|k/v+norm-rope|kv+idx append|q+q-idx|scores+topk|'
          'kv-resolve|attention|gate|out-proj|plan+bell|shared+quant|waitA|VRAM hits|waitB|PCIe grp|waitCPU|'
          'copy+combine|(gap)|head|hc0 norm|hc0 down|hc0 up|hc1 norm|hc1 down|hc1 up|router (proj+topk)').split('|')


def stages(names):
    return re.compile(r'[ (](' + '|'.join(map(re.escape, names)) + r') (-?\d+(?:\.\d+)?)\b')


PF = stages(PREFILL)
VR = stages(VERIFY)
DECODE = stages(('verify', 'commit/emit', 'draft', 'adapt wait', 'adapt join', 'other'))
WAITS = stages(('GPU-reach wait', 'per-layer host', 'CPU', 'stage'))


def zip_dict(names, values):
    return dict(zip(names, map(float, values), strict=True))


def ranked(counter, denominator=1):
    return {k: round(v / denominator, 4) for k, v in counter.most_common(6)}


def engine_summary(path):
    totals, pf, vr, decode, waits = (Counter() for _ in range(5))
    depth = defaultdict(Counter)
    out = {}
    with path.open(errors='replace') as stream:
        for line in stream:
            if m := re.match(r'strata serve: decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', line):
                hits, lookups = map(int, m.groups())
                totals.update(expert_hits=hits, expert_lookups=lookups, expert_reports=1)
            elif m := re.match(r'strata serve: prompt \d+ tokens = .*?, (\d+) generated in .*?drafts accepted (\d+) of (\d+)', line):
                generated, accepted, proposed = map(int, m.groups())
                totals.update(generated=generated, accepted=accepted, drafts=proposed, generations=1)
            elif line.startswith('strata serve: spec depth: accepted/tested '):
                for i, (a, n) in enumerate(re.findall(r'(\d+)/(\d+)', line), 1):
                    depth[i].update(accepted=int(a), tested=int(n))
            elif m := re.match(r'strata decode timing: (\d+) windows, avg T [\d.]+, ([\d.]+) tokens/window, ([\d.]+) ms/window', line):
                n = int(m[1])
                totals.update(windows=n, tokens=n * float(m[2]), window_ms=n * float(m[3]))
                for counter, pattern in ((decode, DECODE), (waits, WAITS)):
                    for label, value in pattern.findall(line):
                        counter[label] += n * float(value)
            elif m := re.match(r'strata prefill timing: (\d+) tokens, GPU timeline (\d+) ms, wall (\d+) ms, host staging (\d+) ms:', line):
                totals.update(zip_dict(('prefill_tokens', 'timeline_ms', 'prefill_wall_ms', 'host_staging_ms'), m.groups()))
                for label, value in PF.findall(line):
                    pf[label] += float(value)
            elif line.startswith('strata decode GPU stages (ms/window):'):
                m = re.search(r'\| total ([\d.]+) ms/window over (\d+) windows', line)
                if m:
                    n = int(m[2])
                    totals.update(verify_windows=n, verify_ms=n * float(m[1]))
                    for layer, section in re.findall(r'(GDN|QSA) layers:([^|]+)', line):
                        for label, value in VR.findall(section):
                            vr[layer + ' ' + label] += n * float(value)
            # Both of these timers are cumulative snapshots, not disjoint samples.
            elif m := re.match(r'strata verify: commit graph ([\d.]+) ms GPU on average over (\d+) commits', line):
                out['commit'] = dict(commits=int(m[2]), gpu_ms_per_commit=float(m[1]))
            elif m := re.match(r'strata mtp draft timing: (\d+) rounds, [\d.]+ steps/round: wall ([\d.]+) ms = round graph ([\d.]+) \+ steps ([\d.]+) GPU .*?between graphs ([\d.]+) \+ tail (-?[\d.]+)', line):
                out['draft'] = dict(rounds=int(m[1]), ms_per_round=zip_dict(
                    ('wall', 'round_graph', 'steps_gpu', 'host_gaps', 'tail'), m.groups()[1:]))
    if totals['expert_reports']:
        hits, lookups = totals['expert_hits'], totals['expert_lookups']
        out.update(expert_reports=totals['expert_reports'], expert_hits=hits, expert_lookups=lookups,
                   expert_misses=lookups-hits, expert_hit_rate=ratio(hits, lookups))
    if totals['generations']:
        out.update(generations=totals['generations'], generated=totals['generated'], accepted=totals['accepted'],
                   drafts=totals['drafts'], draft_acceptance=ratio(totals['accepted'], totals['drafts']))
    if depth:
        out['by_depth'] = dict(depth)
    if n := totals['windows']:
        out['decode'] = dict(windows=n, committed_tokens_per_window=ratio(totals['tokens'], n),
                             ms_per_window=ratio(totals['window_ms'], n), stage_ms_per_window=ranked(decode, n),
                             within_verify_ms_per_window=ranked(waits, n))
    if totals['prefill_tokens']:
        out['prefill'] = dict(tokens=int(totals['prefill_tokens']), gpu_timeline_ms=totals['timeline_ms'],
                              wall_ms=totals['prefill_wall_ms'], host_staging_ms=totals['host_staging_ms'],
                              top_ms=ranked(pf), qsa_select_fraction=ratio(pf.get('qsa select'), totals['timeline_ms'])
                              if 'qsa select' in pf else None)
    if n := totals['verify_windows']:
        out['verify_gpu'] = dict(windows=n, ms_per_window=ratio(totals['verify_ms'], n), top_ms_per_window=ranked(vr, n),
                                 qsa_scores_topk_fraction=ratio(vr['QSA scores+topk'], totals['verify_ms'])
                                 if 'QSA scores+topk' in vr else None)
    return out


def reduce_arm(arm):
    if not released(arm):
        return None
    stamp = signature(arm)
    if not stamp:
        return None
    safety = json.loads((arm / 'safety.json').read_text())
    config = json.loads((arm / 'config.json').read_text())
    env = config.get('cfg', {}).get('extra_env', {})
    flags = [name for name in TIMERS if env.get('STRATA_' + name) == '1']
    result = json.loads((arm / 'result.json').read_text()) if (arm / 'result.json').exists() else None
    profile = config['profile'] or bool(flags)
    if safety['error'] or safety['gpu_free_min_mib'] < 1536 or safety['mem_available_min'] < 8 << 30:
        status = 'safety_failed'
    elif result is None:
        status = 'no_result'
    elif not result['safety_ok']:
        status = 'safety_failed'
    elif profile:
        status = 'diagnostic'
    else:
        status = 'valid_panel' if result['valid'] else 'failed_panel'
    out = dict(stamp=stamp, status=status, profile=profile, instrumentation=flags,
               gpu_free_min_mib=safety['gpu_free_min_mib'], mem_available_min_bytes=safety['mem_available_min'],
               paging_peak_bytes=safety.get('paging_peak'), peak_cgroup_bytes=safety.get('peak_cgroup_bytes'))
    requests = list(rows(arm / 'requests.jsonl')) if (arm / 'requests.jsonl').exists() else []
    scope = 'unscored_requests_including_practice'
    if result:
        samples = result['samples']
        out['startup_s'] = round(result['startup_s'], 3)
        out['panel'] = {k: round(v, 5) for k, v in result.get('summary', {}).items() if k in SUMMARY and number(v)}
        out['correct_samples'] = sum(s.get('correct') is True for s in samples)
        out['samples'] = len(samples)
        # run_panel and run_profile make one unscored practice request. Only
        # exclude it when the serialized result proves the entire alignment.
        if len(requests) == len(samples) + 1 and all(
                all(r[k] == s[k] for k in ('prompt_tokens', 'cached_tokens', 'completion_tokens', 'finish', 'wall_s'))
                for r, s in zip(requests[1:], samples)):
            requests = requests[1:]
            scope = 'panel_requests'
    out[scope] = request_summary(requests)
    if (arm / 'resources.jsonl').exists():
        out['resources'] = resource_summary(arm, requests)
    if (arm / 'engine.log').exists():
        out['engine_including_warmups'] = engine_summary(arm / 'engine.log')
    return out if signature(arm) == stamp else None


def worker(arm):
    try:
        return reduce_arm(arm)
    except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError):
        return dict(status='invalid_receipts')  # never echo raw input or exception text


def analyze(run):
    directory = run / 'cpu-analysis'
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_mode & 0o077:
        raise ValueError('expected private output directory')
    prior = max((p for p in directory.glob('*.json') if p.is_file(follow_symlinks=False)), default=None)
    previous = json.loads(prior.read_text())['arms'] if prior else {}
    summaries = {}
    pending = {}
    for campaign in sorted(run.glob('campaign-*')):
        if not re.fullmatch(r'campaign-\d+', campaign.name) or not campaign.is_dir(follow_symlinks=False):
            continue
        for arm in sorted(campaign.iterdir()):
            if not re.fullmatch(r'\d{3,}-[A-Za-z0-9._-]+', arm.name) or not arm.is_dir(follow_symlinks=False):
                continue
            key = str(arm.relative_to(run))
            old = previous.get(key)
            if old and old.get('stamp') and old['stamp'] == signature(arm):
                summaries[key] = old
            else:
                pending[key] = arm
    reused = len(summaries)
    if pending:
        with ProcessPoolExecutor(max_workers=2) as pool:
            for key, result in zip(pending, pool.map(worker, pending.values(), buffersize=4)):
                if result is not None:
                    summaries[key] = result
    now = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    path = directory / (now + '.json')
    report = dict(arms=dict(sorted(summaries.items())), reused=reused, new_or_changed=len(summaries)-reused,
                  excluded_unfinalized=len(pending)+reused-len(summaries),
                  scope='Device means are sampled, not inference rates. Estimated windows end at receipt append. '
                        'Native stages include warmups and may overlap. Diagnostic and failed arms are not speed verdicts.')
    with path.with_suffix('.partial').open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    os.link(out.name, path)
    os.unlink(out.name)
    print(path, 'reused', reused, 'new_or_changed', len(summaries)-reused,
          'excluded_unfinalized', report['excluded_unfinalized'], dict(Counter(a['status'] for a in summaries.values())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    os.sched_setaffinity(0, os.sched_getaffinity(0) & {25, 26})
    os.nice(max(0, 15 - os.nice(0)))
    analyze(args.run_dir.resolve(strict=True))
