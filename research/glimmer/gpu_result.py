"""Reduce a single private OMP bracket. No model content or host identifiers leave the run."""
import math


# Name, concurrent agents, per-sequence capacity, method.
PROFILES = (('solo', 1, 262144, 'dflash'), ('duo', 2, 262144, 'ngram'), ('quad', 4, 131072, 'ngram'))
CONTROLS = ('qwen-first', 'qwen-last')


def _time(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _ok(wave, width):
    return (wave['ok'] is True and wave['clients'] == width and wave['worker_passes'] == 4
            and len(wave['workers']) == 4 and all(w['ok'] is True for w in wave['workers'])
            and wave['handoff_fidelity'] is True and wave['coordinator']['ok'] is True
            and _time(wave['wall_s']) and wave['verified_task_wall_s'] == wave['wall_s'])


def _retained(report, width, window):
    if report is None:
        return False
    lanes, events = report['lanes'], report['events']
    if (not report['solved'] or not events['complete'] or events['peak_active'] != width
            or [s['id_slot'] for s in lanes] != list(range(width)) or len(events['tasks']) != 2 * width):
        return False
    for name in ('retrieval', 'follow_up'):
        if len({lane[name]['prompt_sha256'] for lane in lanes}) != width:
            return False
    for lane in lanes:
        first, follow = lane['retrieval'], lane['follow_up']
        if not (lane['window'] == window and lane['solved'] and lane['reuse_ok'] and
                .942 * window - 1 <= first['prompt_tokens'] <= .958 * window and
                first['reused_tokens'] == 0 and follow['reused_tokens'] >= .99 * first['prompt_tokens']):
            return False
        tasks = [t for t in events['tasks'] if t['slot'] == lane['id_slot']]
        if len(tasks) != 2:
            return False
        for turn, event in zip((first, follow), tasks):
            if (turn['grade'] != 'solved' or turn['truncated'] or event['truncated']
                    or event['prompt'] != turn['prompt_tokens'] or event['initial'] != turn['reused_tokens']
                    or event['evaluated'] != turn['processed_tokens'] or event['generated'] != turn['completion_tokens']):
                return False
    # A single moment of full width is insufficient: both waves must overlap.
    for batch in (events['tasks'][:width], events['tasks'][width:]):
        if (sorted(t['slot'] for t in batch) != list(range(width)) or
                max(t['launch_s'] for t in batch) >= min(t['release_s'] for t in batch)):
            return False
    return True


def compare(arms, contexts, paging, *, restored):
    clean = bool(restored and not paging['warning'] and not paging['violations'] and
                 paging['swap_in_pages'] == paging['swap_out_pages'] == 0)
    controls = [arms[n]['wave'] for n in CONTROLS]
    valid = clean and all(_ok(w, 1) for w in controls)
    fastest = min(w['wall_s'] for w in controls) if valid else None
    drift = max(w['wall_s'] for w in controls) / fastest - 1 if valid else None
    profiles = {}
    for name, width, window, mode in PROFILES:
        arm = arms[name]
        result = dict(allocated='wave' in arm, omp=False, code=False, full_context=False,
                      gain=None, merits_repeat=False, peak=None)
        profiles[name] = result
        if 'wave' not in arm:
            continue
        wave, events, panel = arm['wave'], arm['events'], arm['panel']
        if events['complete']:
            result['peak'] = events['peak_active']
        result['omp'] = (_ok(wave, width) and events['complete'] and len(events['tasks']) == 10
                         and events['peak_active'] == width and events['totals']['initial'] > 0)
        result['code'] = panel['useful'] == 2 * width and (panel['draft_n'] or 0) > 0
        result['full_context'] = _retained(contexts.get(name), width, window)
        if valid and result['omp']:
            result['gain'] = fastest / wave['wall_s'] - 1
            result['merits_repeat'] = (result['code'] and result['full_context'] and
                                       result['gain'] > max(.05, drift) + 1e-12)
    return dict(restored=restored, timing_clean=clean, comparable_controls=valid,
                control_drift=drift, candidates=profiles, deployment=False)


def markdown(result, arms, contexts):
    """Fixed labels, flags and numbers only; never interpolate model, log or exception text."""
    lines = ['### RTX 3090 · coordinated coding screen', '',
             'One read per worker, four exact answers and a separate blind merge. '
             'Wall includes sandbox and OMP startup; excludes model load. No deployment.', '',
             '| Profile | Reads solved | Merge exact | Server peak slots (OMP) | OMP wall, s | Min free VRAM, MiB |',
             '| --- | ---: | --- | ---: | ---: | ---: |']
    labels = {'qwen-first': 'Qwen4 MTP before', 'solo': '1 × 256K DFlash-2', 'duo': '2 × 256K 4/8',
              'quad': '4 × 128K 4/8', 'qwen-last': 'Qwen4 MTP after'}
    for name, label in labels.items():
        arm = arms.get(name, {})
        if 'wave' not in arm:
            lines.append(f'| {label} | — | — | — | — | — |')
            continue
        w = arm['wave']
        peak = result['candidates'].get(name, {}).get('peak')
        peak = str(int(peak)) if peak is not None else '—'
        merged = 'yes' if w['ok'] and w['handoff_fidelity'] else 'no'
        lines.append(f"| {label} | {w['worker_passes']:d}/4 | {merged} | {peak} | {w['wall_s']:.2f} "
                     f"| {arm['safety']['gpu_free_min_mib']:d} |")
    lines.extend(['', '### Glimmer code diagnostics', '',
                  'Uncached edit/new code pairs, two waves. Throughput includes prefill. '
                  'Task counts vary by width, so this is not a matched speed ranking.', '',
                  '| Profile | Exact useful tasks | Aggregate output tok/s | Draft accepted / proposed | OMP prompt reuse |',
                  '| --- | ---: | ---: | ---: | ---: |'])
    for name, width, _, _ in PROFILES:
        arm = arms.get(name, {})
        if 'panel' not in arm:
            continue
        p = arm['panel']
        draft = f"{p['draft_n_accepted']:d}/{p['draft_n']:d}" if p['draft_n'] else '—'
        counts = arm['events']['totals'] if arm['events']['complete'] else {}
        reuse = f"{100 * counts['initial'] / counts['prompt']:.1f}%" if counts.get('prompt') else '—'
        lines.append(f"| {labels[name]} | {p['useful']:d}/{2 * width} | {p['tokens_per_second']:.2f} | {draft} | {reuse} |")
    lines.extend(['', '### Independent near-95% windows', ''])
    for name, width, _, _ in PROFILES:
        item = result['candidates'][name]
        ctx = contexts.get(name)
        if ctx is None:
            lines.append(f'- **{labels[name]}:** not qualified; no complete long probe.')
            continue
        exact = sum(sum(lane[key]['exact_by_position']) for lane in ctx['lanes'] for key in ('retrieval', 'follow_up'))
        tokens = [s['retrieval']['prompt_tokens'] for s in ctx['lanes']]
        state = 'verified' if item['full_context'] else 'not verified'
        span = f'{min(tokens):,d}' if width == 1 else f'{min(tokens):,d}–{max(tokens):,d}'
        reused = sum(lane['follow_up']['reused_tokens'] for lane in ctx['lanes'])
        lines.append(f"- **{labels[name]}:** {state}, {span} first-turn tokens per lane; "
                     f"{exact:d}/{6 * width} facts; {ctx['wave_wall_s'][0]:.1f} s cold / "
                     f"{ctx['wave_wall_s'][1]:.2f} s follow-up ({reused:,d} tokens reused in total); "
                     f"minimum {ctx['safety']['gpu_free_min_mib']:d} MiB VRAM free.")
    lines.append('')
    if result['comparable_controls']:
        lines.append(f"Both controls passed. Wall drift: {100 * result['control_drift']:.2f}%. One exploratory bracket only.")
        for name, item in result['candidates'].items():
            if item['gain'] is not None:
                lines.append(f"- {labels[name]}: {100 * item['gain']:+.2f}% verified OMP throughput vs faster control.")
    else:
        lines.append('No speed ranking: at least one control, resource, timing or recovery gate did not pass. Times are diagnostic only.')
    picks = [labels[n] for n, item in result['candidates'].items() if item['merits_repeat']]
    lines.extend(['', 'Repeat before any promotion: ' + ', '.join(picks) + '.' if picks else
                  'No candidate cleared every gate for a performance follow-up.',
                  'Qwen4 handback and public generation verified.' if result['restored'] else 'Handback unverified.'])
    return '\n'.join(lines) + '\n'
