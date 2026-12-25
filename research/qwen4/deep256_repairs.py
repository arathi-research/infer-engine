"""Deterministic source mutations. Only quality_sandbox executes replacements."""
import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import tempfile

from deep256_panel import _local, _loop

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SANDBOX = _local('quality_sandbox', ROOT / 'scripts')
CHECK = {'_checks_dir': str(HERE / 'repair_checks'), 'checks': {'repair': {
    'argv': ['/usr/bin/python3', '-I', '-B', '-S', '-W', 'error', '/checks/check.py']}}}
MISMATCH = 'A result or error did not match the contract. Check boundary conditions.'
FAILURES = {
    'syntax': 'Invalid Python syntax.',
    'definition': 'Keep the original signature and use only one plain function and permitted operations.',
    'exception': 'The function raised an unexpected exception.',
    'result-type': 'Return plain JSON-compatible data of the required type.',
    'mutation': 'Do not modify the inputs.',
    'timeout': 'The function exceeded the time limit.',
}


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str


@dataclass(frozen=True)
class _Spec:
    name: str
    path: str
    function: str
    original: str
    mutation: str
    contract: str
    cases: tuple
    helpers: tuple = ()


@dataclass(frozen=True)
class _Fixture:
    task: Task
    gold: str
    broken: str
    cases: bytes
    outputs_sha256: str
    source_sha256: str


def _clip_cases():
    suffix = '\n[remainder omitted: byte limit]'
    n = len(suffix)
    return ((['', n], ''), (['a' * n, n], 'a' * n), (['a' * (n + 1), n], suffix),
            (['é' * n, n + 3], 'é' + suffix), (['A界' * 24, n + 4], 'A界' + suffix),
            (['A界' * 24, n + 3], 'A' + suffix), (['abc' * 40, n + 5], 'abcab' + suffix),
            (['é' * n, n * 2], 'é' * n))


def _schema_cases():
    code = dict(type='integer', enum=[1, 2])
    item = dict(type='object', properties={'name': dict(type='string', const='ok'), 'code': code})
    nested = dict(type='object', properties={'item': item, 'active': dict(type='boolean')})
    good = dict(code=1, name='ok')
    return (([good, item], True), ([dict(good, extra=0), item], False), ([{'code': 1}, item], False),
            ([dict(good, code=3), item], False), ([dict(good, name='OK'), item], False),
            ([dict(item=good, active=False), nested], True),
            ([dict(item=dict(good, code=True), active=True), nested], False),
            ([{}, dict(type='object', properties={})], True), ([1.0, code], False),
            ([False, dict(type='number')], False), ([1.5, dict(type='number')], True),
            ([[], item], False), ([0, dict(type='boolean')], False))


def _overlap_cases():
    def job(*spans):
        return {'intervals': [dict(kind=k, start=a, end=b) for k, a, b in spans]}

    def hit(task, kind, other, start, end):
        return dict(task=task, kind=kind, other_writer=other, start=start, end=end)

    a = job(('judge', 1, 4), ('review', 5, 9), ('writer', 2, 6))
    b = job(('writer', 0, 1), ('writer', 2, 3), ('writer', 4, 6), ('judge', 8, 10))
    c = job(('writer', 0, 7), ('writer', 8, 8))
    jobs = dict(A=a, B=b, C=c)
    return (([{}, ['judge']], []), ([dict(A=a), ['judge', 'writer']], []),
            ([jobs, []], []), ([jobs, ['judge', 'review']], [hit('A', 'judge', 'B', 2, 3),
              hit('A', 'judge', 'C', 1, 4), hit('A', 'review', 'B', 5, 6), hit('A', 'review', 'C', 5, 7)]),
            ([dict(B=b, A=a), ['writer']], [hit('B', 'writer', 'A', 2, 3), hit('B', 'writer', 'A', 4, 6),
              hit('A', 'writer', 'B', 2, 3), hit('A', 'writer', 'B', 4, 6)]))


def _deferral_cases():
    def args(*spans):
        return [dict(start=1e-8, end=3e-8, guard={'grant_deferrals': [
            dict(start_ns=a, end_ns=b) for a, b in spans]})]
    bad = ValueError('invalid fence deferral')
    return ((args(), 0.0), (args((9, 10), (30, 60), (20, 20)), 0.0), (args((1, 50)), 1.0),
            (args((26, 40), (1, 12)), 0.3), (args((15, 20), (10, 25), (16, 22), (21, 28)), 0.9),
            (args((12, 17), (17, 18), (12, 17)), 0.3), (args((0, 15)), bad), (args((40, 35)), bad),
            (args((True, 20)), bad), (args((10, 20.0)), bad))


def _delta_cases():
    def group(pin=10, pout=20, oom=0, kill=0, **identity):
        return {'status': 'observed', 'device': 5, 'inode': 42, 'invocation': 'old', **identity,
                'memory.stat': dict(pswpin=pin, pswpout=pout), 'memory.events': dict(oom=oom, oom_kill=kill)}

    def sample(boot='one', **groups):
        return dict(boot_id=boot, groups=groups)

    unknown = dict(status='unknown_generation')
    prev = sample(a=group(), b=group(), c=group(oom=3, kill=1), d={'status': 'gone'})
    return (([prev, sample()], {}), ([prev, sample('two', a=group())], {'a': unknown}),
            ([prev, sample(a=group(inode=9), b=group(device=8), c=group(invocation='new'),
                           d=group(), e=group())], dict.fromkeys('abcde', unknown)),
            ([prev, sample(a={'status': 'gone'})], {'a': unknown}),
            ([prev, sample(a=group(15), b=group(10, 23), c=group(9, 21, 5, 2))], {
                'a': dict(status='observed', pswpin=5, pswpout=0, oom_delta=dict(oom=0, oom_kill=0)),
                'b': dict(status='charged_subtree', pswpin=0, pswpout=3, oom_delta=dict(oom=0, oom_kill=0)),
                'c': dict(status='unknown_reset', pswpin=-1, pswpout=1, oom_delta=dict(oom=2, oom_kill=1))}),
            ([prev, sample(a=group(11, 0), b=group())], {
                'a': dict(status='unknown_reset', pswpin=1, pswpout=-20, oom_delta=dict(oom=0, oom_kill=0)),
                'b': dict(status='observed', pswpin=0, pswpout=0, oom_delta=dict(oom=0, oom_kill=0))}))


def _option_cases():
    old, key = '--spec-draft-n-cpu-moe', '--spec-draft-ncmoe'
    repeated = ValueError('unexpected or repeated worker option')
    missing = ValueError('worker option missing its value')
    return (([[]], {}), ([['--offline', '-b', '512', '--slots']], {'--offline': None, '-b': '512', '--slots': None}),
            ([[old, '0', '--no-mmproj']], {key: '0', '--no-mmproj': None}), ([[key, '3']], {key: '3'}),
            ([[key, '0', old, '1']], repeated), ([[old, '0', key, '1']], repeated),
            ([['--jinja', '--jinja']], repeated), ([['stray']], repeated), ([['--no-webui', 'stray']], repeated),
            ([['-t']], missing), ([['-t', '--slots']], missing), ([['-x', '-1']], missing),
            ([['--other', '']], {'--other': ''}))


def _metric_cases():
    def result(medians, n, gain, noise, above, ok):
        return dict(medians=medians, n=n, worst_gain=gain, noise=noise, above_noise=above, secondary_ok=ok)
    return ((['rate', [[1, 8, 16], [11, 12, 13], [4, 4, 100]]], result([8, 12, 4], 3, 0.5, 1.0, False, True)),
            (['latency_s', [[8], [2], [4]]], result([8, 2, 4], 1, 1.0, 1.0, False, True)),
            (['wall_s', [[3, 5], [2, 2], [5, 3]]], result([4.0, 2.0, 4.0], 2, 1.0, 0.0, True, True)),
            (['rate', [[100], [101], [100]]], result([100, 101, 100], 1, 1.01-1, 0.0, False, True)),
            (['rate', [[100], [97], [100]]], result([100, 97, 100], 1, .97-1, 0.0, False, True)),
            (['rate', [[4], [6], [8]]], result([4, 6, 8], 1, -.25, 1.0, False, False)))


def _summary_cases():
    def row(p, c, **timings):
        return dict(prompt_tokens=p, cached_tokens=c, completion_tokens=5, ttft_s=.25, wall_s=1.5,
                    finish='stop', timings=timings)
    cold = row(10, 0, draft_n=2, draft_n_accepted=2)
    warm = [dict(row(10, 5, cache_n=5, prompt_n=5, draft_n=3, draft_n_accepted=1),
                 ttft_s=.75, finish='length'), row(5, 5, draft_n=1, draft_n_accepted=2)]
    invalid = [row(3, None), row(2, True), row(1, -1), row(5, 6), row(5, 3, cache_n=1), row(5, 2, prompt_n=5)]
    one = dict(requests=1, prompt_tokens=10, cached_tokens=0, fresh_tokens=10, cache_fraction=0.0,
               completion_tokens=5, length_stops=0, wall_s=1.5, median_ttft_s=.25, draft_reports=1,
               drafts=2, accepted=2, draft_acceptance=1.0)
    two = dict(requests=2, prompt_tokens=15, cached_tokens=10, fresh_tokens=5, cache_fraction=.666667,
               completion_tokens=10, length_stops=1, wall_s=3.0, median_ttft_s=.5, draft_reports=1,
               drafts=3, accepted=1, draft_acceptance=.333333)
    empty = dict(one, prompt_tokens=0, fresh_tokens=0, cache_fraction=None, drafts=0, accepted=0, draft_acceptance=None)
    return (([[]], dict(requests=0, unknown_cache_requests=0)), ([invalid], dict(requests=6, unknown_cache_requests=6)),
            ([[cold, *invalid, *warm]], dict(requests=9, unknown_cache_requests=6, cold=one, warm=two)),
            ([[row(0, 0, draft_n=0, draft_n_accepted=0)]], dict(requests=1, unknown_cache_requests=0, cold=empty)),
            ([[row(0, 0, draft_n=1, draft_n_accepted=True)]], dict(requests=1, unknown_cache_requests=0,
                                                                   cold=dict(empty, draft_reports=0))))


_POLICY = 'scripts/coding_policy_v1.py'
_SCORE = 'scripts/coding_cpu_score.py'
_SPECS = (
    _Spec('utf8-clipping', _POLICY, 'clipped', 'len(data) <= limit', 'len(text) <= limit',
          'limit is a UTF-8 byte budget at least as large as the suffix. Preserve fitting text exactly. '
          'Otherwise keep the longest complete prefix that fits together with the existing omission suffix.', _clip_cases()),
    _Spec('recursive-schema', _POLICY, 'matches', 'and all(matches', 'and any(matches',
          'Return a bool. Enforce exact primitive types (numbers accept int or float, not bool), const and enum. '
          'Objects need exactly the specified keys and every property must match recursively, including empty objects.',
          _schema_cases()),
    _Spec('writer-overlap', _SCORE, 'overlap', 'if lo < hi:', 'if lo <= hi:',
          'For each interval whose kind is in what, report its positive-duration intersections with writer spans '
          'of other jobs only. Preserve the shown output fields, nested input iteration order and multiplicity.', _overlap_cases()),
    _Spec('deferred-wall', _SCORE, 'blocked_fraction', 'mark = max(mark,end)', 'mark = end',
          'Return the float fraction of the positive warm wall covered by the union of deferrals. Round wall seconds '
          'to ns, clip intervals, handle nesting and arbitrary order. Validate even out-of-wall spans: positive integer '
          'ns (not bool), start <= end. _require(condition, message) raises ValueError(message); keep the diagnostic.',
          _deferral_cases(), ('_require',)),
    _Spec('subtree-deltas', 'scripts/handoff_resources.py', 'deltas', 'min(fields.values()) < 0',
          'min(fields.values()) <= 0', 'Report current groups only. For missing, unobserved or changed identity/boot '
          'report only unknown_generation. Otherwise include signed swap and OOM deltas. A negative swap delta takes '
          'priority as unknown_reset; positive swap-out means charged_subtree; otherwise observed.', _delta_cases()),
    _Spec('launcher-options', 'research/qwen4/compare_v2.py', '_options', 'key not in opts',
          'not opts.get(key)', 'Parse string argv. Canonicalize --spec-draft-n-cpu-moe to --spec-draft-ncmoe '
          'before rejecting duplicates. Each dash-prefixed key consumes one non-dash-prefixed value except the existing '
          '_SWITCHES, which take none. os.fspath, _SWITCHES and require(condition, message) are available. Preserve '
          'the ValueError messages and None for switches.', _option_cases(), ('require', '_SWITCHES')),
    _Spec('bracket-metric', 'research/qwen4/deep256_panel.py', '_metric', 'best = max(x, z)', 'best = min(x, z)',
          'arrays contains positive samples for left control, candidate and right control. Use statistics.median '
          '(available as median); invert medians only for names ending in _s. Compare against the stronger control. '
          'Noise is stronger/weaker minus one. Require strict gain over both noise and 1%; allow exactly a 3% '
          'secondary loss. Preserve raw medians, n and all output keys.', _metric_cases()),
    _Spec('cache-report', 'research/qwen4/deep256_traces.py', 'request_summary', '0 <= a <= n', '0 <= a < n',
          'Preserve the complete warm/cold summary and unknown-cache accounting. Count a draft report only for exact '
          'integer counts with nonnegative accepted not exceeding proposed, including zero proposals and perfect '
          'acceptance. Use totals for ratios. defaultdict, median and ratio(n,d) (six decimals, None for zero '
          'denominator) are provided.', _summary_cases(), ('ratio',)),
)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _source(path):
    # Parse trusted checkout text, never import operational scripts or their side effects.
    raw = (ROOT / path).read_bytes()
    text = raw.decode()
    definitions = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            definitions[node.name] = node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            definitions[node.targets[0].id] = node
    return text, definitions, _sha(raw)


def _specs(expanded):
    if not expanded:
        return _SPECS
    from deep256_extra_repairs import SPECS
    return _SPECS + SPECS


@lru_cache(maxsize=2)
def _fixtures(expanded=False):
    fixtures = {}
    source = lru_cache(maxsize=None)(_source)  # Release the full module trees after extraction.
    for spec in _specs(expanded):
        text, defs, sha = source(spec.path)
        fn = defs[spec.function]
        gold = ast.get_source_segment(text, fn)
        if gold.count(spec.original) != 1 or spec.name in fixtures:
            raise RuntimeError('invalid repair mutation: ' + spec.name)
        broken = gold.replace(spec.original, spec.mutation)
        prompt = (f'Repair this Python function from {spec.path}.\n{spec.contract}\n\n'
                  f'Broken function:\n```python\n{broken}\n```\n\n'
                  'Return one replacement function in a single fenced block labelled python and no other text. '
                  'Keep the exact signature. Make a minimal fix using the same operations and available helpers. '
                  'Do not mutate inputs. No imports, I/O, decorators, extra definitions or introspection.')
        suite = dict(name=fn.name, params=[a.arg for a in fn.args.args],
                     helpers='\n'.join(ast.get_source_segment(text, defs[k]) for k in spec.helpers),
                     inputs=[args for args, _ in spec.cases])
        results = [['ValueError', str(x)] if isinstance(x, ValueError) else ['return', x] for _, x in spec.cases]
        # Preserve dictionary insertion order in the inputs (notably overlap's task order).
        cases = json.dumps(suite, separators=(',', ':'), allow_nan=False).encode()
        fixtures[spec.name] = _Fixture(Task(spec.name, prompt), gold, broken, cases, _sha(_json(results)), sha)
    return fixtures


def tasks(*, expanded=False):
    return [fixture.task for fixture in _fixtures(expanded).values()]


def grade(task, reply: str, *, expanded=False):
    fixture = _fixtures(expanded)[task.name]
    if fixture.task != task:
        raise ValueError('repair prompt drift')
    if not isinstance(reply, str) or len(reply) > 16384:
        return dict(ok=False, reason='Expected a short replacement function.')
    parts = reply.strip().split('```')
    if (len(parts) != 3 or parts[0] or parts[2] or
            not re.fullmatch(r'python[ \t]*\r?\n.+\n', parts[1], re.S)):
        return dict(ok=False, reason='Return just one python fenced code block.')
    try:
        source = parts[1].split('\n', 1)[1].encode()
    except UnicodeEncodeError:
        return dict(ok=False, reason='Expected valid UTF-8.')
    with tempfile.TemporaryDirectory(prefix='repair-') as tmp:
        root = Path(tmp)
        (root / 'replacement.txt').write_bytes(source)
        (root / 'cases.json').write_bytes(fixture.cases)
        result = SANDBOX.run_check(CHECK, root, 'repair')
    if (not result['ok'] or result['exit_code'] != 0 or result['stderr'] or result['output_truncated']
            or 'error' in result):
        raise SANDBOX.SandboxUnavailable('repair sandbox did not complete cleanly')
    output = result['stdout']
    if output == 'outputs:' + fixture.outputs_sha256 + '\n':
        return dict(ok=True, reason='')
    if re.fullmatch(r'outputs:[0-9a-f]{64}\n', output):
        return dict(ok=False, reason=MISMATCH)
    if output.endswith('\n') and output[:-1] in FAILURES:
        return dict(ok=False, reason=FAILURES[output[:-1]])
    raise SANDBOX.SandboxUnavailable('invalid repair checker receipt')


def preflight(*, expanded=False):
    rows = []
    for spec in _specs(expanded):
        f = _fixtures(expanded)[spec.name]
        clean, mutant = (f'```python\n{code}\n```' for code in (f.gold, f.broken))
        if _loop(clean) or _loop(mutant):
            raise RuntimeError('stream guard rejects repair control: ' + spec.name)
        good = grade(f.task, clean, expanded=expanded)
        bad = grade(f.task, mutant, expanded=expanded)
        if not good['ok'] or bad != dict(ok=False, reason=MISMATCH):
            raise RuntimeError(f'repair controls failed: {spec.name}: clean={good}, mutant={bad}')
        rows.append(dict(name=f.task.name, source=spec.path, function=spec.function, source_sha256=f.source_sha256,
                         prompt_sha256=_sha(f.task.prompt.encode()), gold_sha256=_sha(f.gold.encode()),
                         broken_sha256=_sha(f.broken.encode()), cases=len(spec.cases), inputs_sha256=_sha(f.cases),
                         outputs_sha256=f.outputs_sha256, gold_ok=True, broken_ok=False))
    return dict(schema=1, tasks=rows, grader_sha256=_sha(Path(__file__).read_bytes()),
                checks_sha256=_sha((HERE / 'repair_checks/check.py').read_bytes()),
                sandbox_sha256=_sha(Path(SANDBOX.__file__).read_bytes()))
