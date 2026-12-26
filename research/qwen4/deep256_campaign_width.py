"""Fixed-recipe serial and concurrent admission, occupancy and coding rate."""
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time

import deep256_campaign as c
from deep256_campaign_profile import Profile
import deep256_panel as p
from deep256_nano_panel import CHECK_SECONDS
from deep256_panel import need as _need

PROFILES = {'duo': Profile.DUO, 'quad': Profile.QUAD}
ORDER = ('A1', 'B', 'A2')


def _source_nodes(path, names):
    tree = ast.parse(Path(path).read_text())
    nodes = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in names:
            nodes[node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in names:
                    nodes[target.id] = ast.dump(node, include_attributes=False)
    _need(set(nodes) == names, 'incomplete recipe source')
    return nodes


def prepare(run, track, fixtures):
    _need(track in PROFILES, 'unsupported width profile')
    import deep256_host as h
    profile = PROFILES[track]
    public = h.SRC/'picker_local_native.py'
    installed = h.APP/'scripts/picker_local_native.py'
    recipe_names = {'qwen4_strata_selected_arm', 'qwen4_strata_recipe', '_qwen4_strata_mtp',
                    '_qwen4_strata_config', 'Qwen4StrataRecipe',
                    'QWEN4_STRATA_DEFAULT_ARMS', '_QWEN4_STRATA_ARM',
                    '_QWEN4_STRATA_ROOT', '_QWEN4_STRATA_STAGE',
                    '_QWEN4_STRATA_BUNDLE', '_QWEN4_STRATA_EXE'}
    recipe = _source_nodes(public, recipe_names)
    _need(recipe == _source_nodes(installed, recipe_names), 'installed recipe differs from public recipe')
    registry_names = {'_recipe', 'LOCAL_MODELS', 'QWEN4_STRATA_MODELS', '_qwen4_256k_default'}
    _need(_source_nodes(h.SRC/'picker_library.py', registry_names) ==
          _source_nodes(h.APP/'scripts/picker_library.py', registry_names), 'installed model registry differs')
    h.native.preflight(profile.model)
    cfg = h.native._qwen4_strata_config(profile.model, '', run/'comparison')
    # Public roots are environment-derived; the sealed copy uses constants.
    # Resolve both in separate interpreters so even a changed import binding,
    # home directory, data root or library target cannot pass on syntax alone.
    script = """import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import picker_local_native as native
cfg = native._qwen4_strata_config(sys.argv[2], '', Path(sys.argv[3]))
print(json.dumps(cfg, allow_nan=False))
"""
    actual = subprocess.check_output([sys.executable, '-I', '-B', '-c', script, installed.parent,
                                      profile.model, run/'comparison'], text=True, timeout=5)
    _need(json.loads(actual) == cfg, 'installed recipe has different effective arguments')
    cfg.pop('api_key')
    cfg.pop('log')
    profile.argv(cfg)
    args = cfg['args']
    draft = Path(args[args.index('--mtp')+1])
    _need(draft == h.native._QWEN4_STRATA_STAGE/'mtp-q4_0' and
          draft.resolve(strict=True) != h.native._QWEN4_256K_MTP.resolve(strict=True), 'wrong staged draft')
    draft_hashes = {}
    for name in ('dense.bin', 'dense.txt', 'experts.bin', 'draft_vocab.bin'):
        path = draft/name
        with path.open('rb') as f:
            draft_hashes[name] = hashlib.file_digest(f, 'sha256').hexdigest()
    diagnostic_manifest = []
    for body, _ in _diagnostic_inputs(profile, fixtures):
        render, n = fixtures.measure(body)
        _need(0 < n <= profile.context-body['max_tokens'], 'diagnostic exceeds slot')
        diagnostic_manifest.append(dict(request=p.digest(body), render=render, n=n))
    return dict(profile=profile.name, trial=cfg, order=list(ORDER), recipe=p.digest(recipe), draft=draft_hashes,
                diagnostic=diagnostic_manifest, width=profile.width, **_schedule(profile))


def _schedule(profile):
    # Every released check is reserved, including independent holdouts.
    # Nominal arm: load 16s, warm + diagnostic 8s, coding 25s, drain 12s.
    # The driver refuses admission when this exceeds its work allowance.
    schedule = groups(profile.width)
    checks = {t.name: c.checks(t) for t in c.tasks()}
    pending = [sum(checks.get(name, 0) for name in wave) for wave in schedule]
    peak = max(pending)
    reserve = peak*CHECK_SECONDS
    return dict(minimum_s=16+3*61+reserve, arm_s=61+reserve, peak_checks=peak, wave_checks=pending,
                task_ids=list(checks), groups=schedule)


def groups(width):
    _need(width in (2, 4), 'unsupported width')
    names = [t.name for t in c.tasks()]
    names.insert(11, 'tool0')
    names.append('tool1')
    _need(len(names) == 24 and len(set(names)) == 24, 'bad job roster')
    return [names[i:i+width] for i in range(0, 24, width)]


def _parallel(jobs, chat, abort, observe=None):
    """Owner controls receipts; errors interrupt all sockets before thread joins."""
    barrier = threading.Barrier(len(jobs)+1)
    def run(body):
        barrier.wait(timeout=5)
        try:
            return chat(body)
        except BaseException:
            abort()
            raise

    pool = ThreadPoolExecutor(max_workers=len(jobs))
    try:
        futures = [pool.submit(run, body) for body in jobs]
        barrier.wait(timeout=5)
        observation = observe() if observe else None
        rows = [None]*len(futures)
        indices = {future: i for i, future in enumerate(futures)}
        for future in as_completed(futures):
            rows[indices[future]] = future.result()
        return rows, [row['stream_lifetime'] for row in rows], observation
    except BaseException:
        barrier.abort()
        abort()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _diagnostic_inputs(profile, fixtures):
    # Distinct keyed archives and exact expected replies detect cross-slot contamination.
    rows = []
    for i in range(profile.width):
        key = hashlib.sha256(f'width-diagnostic-173-{i}'.encode()).hexdigest()[:16]
        archive = fixtures.bundle(2048, f'Private archive {i}.\n', [(.4, f'\nAccess code: [{key}]\n')],
                                  '\nReturn only the access code without brackets.')
        rows.append((c.off(archive, 32), key))
    return rows


def diagnostic(profile, chat, budget, slots, abort, fixtures, *, emit=None):
    inputs = _diagnostic_inputs(profile, fixtures)
    bodies, expected = zip(*inputs, strict=True)
    budget()
    rows, lives, observation = _parallel(bodies, chat, abort, lambda: slots(wait_busy=True))
    start, end, slot_rows = observation
    busy = profile.slots(slot_rows)
    common_start = max(v[0] for v in lives)
    common_end = min(v[1] for v in lives)
    inside = common_start <= start < end <= common_end
    if emit is not None:
        emit(dict(event='occupancy', busy=busy, inside=inside, observation_s=end-start,
                  overlap_s=max(0., common_end-common_start)))
    _need(start < end and busy == list(range(profile.width)), 'missing busy slot evidence')
    _need(inside, 'slot observation outside concurrent requests')
    for body, row, answer in zip(bodies, rows, expected, strict=True):
        c.validate(row, body, fixtures, profile=profile)
        _need(row['content'].strip() == answer, 'cross-slot archive mismatch')
    return dict(overlap_s=common_end-common_start, observation_s=end-start, busy=busy,
                slots=profile.width, passed=True)


def measure(profile, parallel, chat, budget, emit, slots, abort, fixtures):
    c.warm(chat, fixtures, emit, profile=profile)
    diagnostic_result = diagnostic(profile, chat, budget, slots, abort, fixtures, emit=emit)
    tasks = {t.name: t for t in c.tasks()}
    cases, tools, waves = [], [], []
    panel_start = time.monotonic()
    for names in groups(profile.width):
        reserve = sum(c.checks(tasks[n])*CHECK_SECONDS for n in names if n in tasks)
        allowance = budget()-reserve
        _need(allowance > 3, 'insufficient wave grading reserve')
        cutoff = time.monotonic()+allowance

        def dispatch(body):
            _need(time.monotonic() < cutoff, 'dispatch consumed wave grading reserve')
            return chat(body, deadline=cutoff)

        bodies = [c.off(tasks[n].prompt) if n in tasks else c.tool_body(int(n[-1])) for n in names]
        release = time.monotonic()
        if parallel:
            rows, lives, _ = _parallel(bodies, dispatch, abort)
        else:
            rows, lives = [], []
            for body in bodies:
                rows.append(dispatch(body))
                lives.append(rows[-1]['stream_lifetime'])
        joined = time.monotonic()
        _need(joined < cutoff, 'stream consumed wave grading reserve')
        _need(len(rows) == len(names) == len(lives) and all(release <= a < b <= joined for a, b in lives),
              'missing wave output or invalid lifetime')
        for index, (n, body, row, life) in enumerate(zip(names, bodies, rows, lives, strict=True)):
            try:
                render = c.validate(row, body, fixtures, profile=profile)
            except p.Invalid:
                for j in range(index, len(rows)):
                    emit(c.unscored(names[j], rows[j], rejected=j == index))
                raise
            item = c.sample(n, body, row, render, queue_s=life[0]-release)
            item['service_s'] = row['wall_s']
            if n in tasks:
                _need(budget() > reserve, 'late grader admission')
                verdict = c.grade(tasks[n], row['content'])
                reserve -= c.checks(tasks[n])*CHECK_SECONDS
                item.update(primary=verdict['ok'], verified=verdict['verified'], code=verdict['code'], holdout=verdict['holdout'],
                            verdict_s=time.monotonic()-release)
                cases.append(item)
            else:
                tools.append(item)
            emit(item)
        end = time.monotonic()
        overlap = max(0.0, min(v[1] for v in lives)-max(v[0] for v in lives))
        waves.append(dict(names=names, release_s=release-panel_start, elapsed_s=end-release, overlap_s=overlap,
                          streams=[[a-release, b-release] for a, b in lives],
                          solved=sum(int(v['verified']) for v in cases if v['name'] in names)))
    wall = time.monotonic()-panel_start
    return dict(cases=cases, tool=tools[0], tools=tools, waves=waves, wall_s=wall,
                diagnostic=diagnostic_result, width=profile.width, parallel=parallel)


def decide(arms):
    _need(len(arms) == 3 and [a['parallel'] for a in arms] == [False, True, False], 'wrong arm order')
    width = arms[0]['width']
    expected = groups(width)
    for arm in arms:
        diagnostic = arm['diagnostic']
        _need(arm['width'] == width and diagnostic['passed'] is True and
              diagnostic['slots'] == width and 0 < diagnostic['observation_s'] <= diagnostic['overlap_s']
              and diagnostic['busy'] == list(range(width)) and
              [w['names'] for w in arm['waves']] == expected and
              [t['name'] for t in arm['tools']] == ['tool0', 'tool1'], 'invalid width evidence')
        _need(all(w['elapsed_s'] > 0 and w['overlap_s'] >= 0 and
                  (arm['parallel'] or w['overlap_s'] == 0) for w in arm['waves']), 'invalid wave timing')
        last = 0
        for wave in arm['waves']:
            intervals = wave['streams']
            _need(len(intervals) == width and all(0 <= a < b <= wave['elapsed_s'] for a, b in intervals)
                  and wave['release_s']+1e-8 >= last, 'invalid wave intervals')
            last = wave['release_s']+wave['elapsed_s']
            common = max(0, min(b for a, b in intervals)-max(a for a, b in intervals))
            _need(math.isclose(common, wave['overlap_s'], abs_tol=1e-8) and
                  (arm['parallel'] or all(b <= a for (_, b), (a, _) in zip(intervals, intervals[1:]))),
                  'inconsistent overlap evidence')
            _need(wave['solved'] == sum(int(r['verified']) for r in arm['cases'] if r['name'] in wave['names']),
                  'wave verdict mismatch')
        _need(last <= arm['wall_s']+1e-8, 'wave outside measured makespan')
    batches = [[(a['waves'][i]['solved'], a['waves'][i]['elapsed_s']) for a in arms]
               for i in range(len(expected))]
    fixed = [a['wall_s']-sum(w['elapsed_s'] for w in a['waves']) for a in arms]
    _need(all(math.isfinite(x) and x >= 0 for x in fixed), 'unaccounted panel time')
    result = c.compare(arms, batches=batches, fixed=fixed, lossless=False, width=True)
    checks = [c.checks(task) for task in c.tasks()]
    for arm in arms:
        for case, count in zip(arm['cases'], checks, strict=True):
            primary, held = case['primary'], case['holdout']
            _need(type(primary) is bool and (type(held) is bool if count == 2 else held is None)
                  and case['verified'] == (primary and held is not False) == (case['code'] == 'pass'),
                  'missing or inconsistent width verdict')
    if any((a['primary'], a['holdout'], a['code']) != (z['primary'], z['holdout'], z['code'])
           for a, z in zip(arms[0]['cases'], arms[2]['cases'], strict=True)):
        result['reasons'].append('unstable control verdicts')
        result['quality'] = result['passed'] = False
    tool_keys = ('name', 'prompt', 'request', 'answer', 'finish', 'n', 'out', 'cached', 'thought')
    signatures = [p.digest([[tool[k] for k in tool_keys] for tool in arm['tools']]) for arm in arms]
    if len(set(signatures)) != 1:
        result['reasons'].append('tool negative control drift')
        result['quality'] = result['passed'] = False
    if not all(w['overlap_s'] > 0 for w in arms[1]['waves']):
        result['reasons'].append('incomplete concurrent request overlap')
        result['quality'] = result['passed'] = False
    result['changed_outputs'] = [b['name'] for a, b, d in zip(*(arm['cases'] for arm in arms), strict=True)
                                 if not a['answer'] == b['answer'] == d['answer']]
    result['service_s'] = [c.summary(row['service_s'] for row in arm['cases']) for arm in arms]
    return result


def execute(window, fixtures, validate):
    def compare(win):
        profile = Profile[win.plan['profile']]
        diagnostic_manifest = []
        for body, _ in _diagnostic_inputs(profile, fixtures):
            render, n = fixtures.measure(body)
            diagnostic_manifest.append(dict(request=p.digest(body), render=render, n=n))
        _need(PROFILES.get(win.plan['track']) is profile and
              all(win.plan['spec'][k] == v for k, v in _schedule(profile).items()) and
              win.plan['spec']['diagnostic'] == diagnostic_manifest and
              win.plan['spec']['order'] == list(ORDER), 'width plan drift')
        arms = []
        for label in ORDER:
            arms.append(win.arm(label, win.plan['trial'],
                lambda chat, budget, emit, slots, abort, parallel=label == 'B':
                    measure(profile, parallel, chat, budget, emit, slots, abort, fixtures), validate))
        return decide(arms)
    return window.execute(compare)
