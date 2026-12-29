"""Freeze two fresh repair panels and measure labelled mutant survival, not model quality."""
import ast
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import deep256_fresh_fulfillment as fulfillment
import deep256_fresh_metering as metering
import deep256_panel as p
import deep256_prefix_audit as audit
import deep256_repairs as repairs


_PANELS = {
    'fulfillment': (fulfillment, ('ful_allocate_lots', 'ful_substitute_bundles', 'ful_reserved_stock',
                                  'ful_pack_cutoff', 'ful_dispatch_manifest', 'ful_pick_origin')),
    'metering': (metering, ('met_tiered', 'met_credits', 'met_window', 'met_prorate',
                            'met_allocate', 'met_daily_peak')),
}
_HERE = Path(__file__).resolve().parent
_LOADED = {domain: repairs._sha(Path(module.__file__).read_bytes())
           for domain, (module, _) in _PANELS.items()}


@dataclass(frozen=True)
class _Record:
    primary: repairs._Fixture
    holdout: repairs._Fixture
    near_miss: str
    primary_count: int
    holdout_count: int


def _signature(name, code):
    try:
        body = ast.parse(code).body
    except SyntaxError:
        raise p.Invalid('invalid control syntax') from None
    p.need(len(body) == 1 and isinstance(body[0], ast.FunctionDef), 'invalid control definition')
    fn = body[0]
    args = fn.args
    params = [arg.arg for arg in args.args]
    p.need(fn.name == name and not (fn.decorator_list or fn.returns or getattr(fn, 'type_params', ())
           or args.posonlyargs or args.kwonlyargs or args.defaults or args.vararg or args.kwarg
           or any(arg.annotation for arg in args.args)) and len(set(params)) == len(params),
           'invalid control signature')
    return params


def _json_value(x):
    if type(x) is list:
        return all(map(_json_value, x))
    if type(x) is dict:
        return all(type(k) is str and _json_value(v) for k, v in x.items())
    return x is None or type(x) in (str, bool, int) or (type(x) is float and math.isfinite(x))


def _fixture(name, problem):
    p.need(type(problem) is tuple and len(problem) == 7 and problem[0] == name, 'fresh roster drift')
    _, contract, gold, broken, primary, holdout, near = problem
    p.need(all(type(s) is str and s.strip() and '```' not in s for s in (contract, gold, broken, near)),
           'invalid repair metadata')
    params = _signature(name, gold)
    p.need(params == _signature(name, broken) == _signature(name, near), 'changed repair signature')
    seen = set()
    for cases, minimum in ((primary, 4), (holdout, 3)):
        p.need(type(cases) is tuple and len(cases) >= minimum, 'insufficient repair cases')
        for case in cases:
            p.need(type(case) is tuple and len(case) == 2, 'invalid repair case')
            args, expected = case
            p.need(type(args) is list and len(args) == len(params) and _json_value(args), 'invalid arguments')
            p.need(_json_value(expected) or (type(expected) is ValueError and len(expected.args) == 1
                   and type(expected.args[0]) is str), 'invalid expected outcome')
            key = repairs._json(args)
            p.need(key not in seen, 'reused repair inputs')
            seen.add(key)

    # Only public fields enter either the short prompt or the repository snapshot.
    prompt = (f'Repair this Python function.\n{contract}\n\nBroken function:\n```python\n{broken}\n```\n\n'
              'Return one replacement function in a single fenced block labelled python and no other text. '
              'Keep the exact signature. Make a minimal fix. Do not mutate inputs. No imports, I/O, decorators, '
              'extra definitions or introspection.')
    task = repairs.Task(name, prompt)
    return _Record(audit._suite(task, gold, broken, '', primary),
                   audit._suite(task, gold, broken, '', holdout), near, len(primary), len(holdout))


@lru_cache(maxsize=2)
def _group(domain):
    module, names = _PANELS[domain]
    problems = module.PROBLEMS
    p.need(type(problems) is tuple and len(problems) == len(names), 'incomplete fresh panel')
    return tuple(_fixture(name, problem) for name, problem in zip(names, problems))


def suites():
    return {domain: _group(domain) for domain in _PANELS}


def manifest(source: Path) -> dict:
    """Bind the exact source bytes and ordered, materialized controls before any grading."""
    p.need(source.resolve() == _HERE, 'wrong fresh panel source')
    plan = []
    for domain, (module, _) in _PANELS.items():
        path = source / f'deep256_fresh_{domain}.py'
        p.need(path.resolve() == Path(module.__file__).resolve() and
               repairs._sha(path.read_bytes()) == _LOADED[domain], 'fresh panel source drift')
        for record in _group(domain):
            base = record.primary
            plan.append((domain, base.task.name, p.digest(base.task.prompt), base.source_sha256,
                         p.digest(base.broken), p.digest(record.near_miss),
                         [(repairs._sha(f.cases), f.outputs_sha256) for f in (base, record.holdout)]))
    return dict(source_sha256=_LOADED.copy(), plan_sha256=p.digest(plan))


def grade_fixture(record):
    """Private diagnostics: isolated verdicts and fixed public reasons, never case or answer text."""
    base = record.primary
    results = {}
    for label, code in (('gold', base.gold), ('broken', base.broken), ('near_miss', record.near_miss)):
        reply = f'```python\n{code.rstrip()}\n```'
        results[label] = dict(primary=audit.check(base, reply), holdout=audit.check(record.holdout, reply))
    return results


def _summary(rows):
    n = len(rows)
    gold = sum(r['gold']['primary']['ok'] and r['gold']['holdout']['ok'] for r in rows)
    kills = {}
    for label in ('broken', 'near_miss'):
        pairs = [(r[label]['primary']['ok'], r[label]['holdout']['ok']) for r in rows]
        kills[label] = dict(primary=sum(not a for a, _ in pairs), holdout=sum(not b for _, b in pairs),
                            combined=sum(not (a and b) for a, b in pairs))
    mutants = 2 * n
    before = mutants - sum(k['primary'] for k in kills.values())
    after = mutants - sum(k['combined'] for k in kills.values())
    return dict(tasks=n, grades=6*n, gold_pass_both=gold, kills=kills, labelled_mutants=mutants,
                primary_false_accepts=before, combined_false_accepts=after,
                primary_false_accept_rate=before/mutants, combined_false_accept_rate=after/mutants,
                screen=gold == n and kills['broken']['primary'] == n and
                kills['near_miss']['primary'] == 0 and kills['near_miss']['holdout'] == n)


def study(source: Path) -> dict:
    frozen = manifest(source)
    domains, rows = {}, []
    for domain, group in suites().items():
        grades = [grade_fixture(f) for f in group]
        domains[domain] = dict(primary_cases=sum(f.primary_count for f in group),
                               holdout_cases=sum(f.holdout_count for f in group), **_summary(grades))
        rows.extend(grades)
    return dict(**frozen, domains=domains, primary_cases=sum(d['primary_cases'] for d in domains.values()),
                holdout_cases=sum(d['holdout_cases'] for d in domains.values()), **_summary(rows))
