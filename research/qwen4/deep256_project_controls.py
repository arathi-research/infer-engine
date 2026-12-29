"""Validate two blind project panels and grade their labelled repair controls."""
import ast
from functools import lru_cache
import math
from pathlib import Path
import re

import deep256_context_closure as closure
import deep256_panel as p
import deep256_prefix_audit as audit
import deep256_project_library as library
import deep256_project_telemetry as telemetry
import deep256_repair_power as power
import deep256_repairs as repairs

_PROVIDERS = {'library': library, 'telemetry': telemetry}
_KINDS = ('local', 'local', 'direct', 'direct', 'transitive', 'transitive')
_SYMBOL = re.compile(r'\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*\b')
_FILENAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*\.py')
_BINARY = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
           ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)
_UNARY = (ast.UAdd, ast.USub, ast.Invert)
_HERE = Path(__file__).resolve().parent
_SOURCES = {**{domain: Path(module.__file__).resolve() for domain, module in _PROVIDERS.items()},
            'controls': Path(__file__).resolve(), 'selector': Path(closure.__file__).resolve(),
            'repair_power': Path(power.__file__).resolve(), 'prefix_audit': Path(audit.__file__).resolve(),
            'repairs': Path(repairs.__file__).resolve(), 'checker': _HERE / 'repair_checks/check.py'}


def _source_hashes(source):
    p.need(source.resolve() == _HERE, 'wrong project control source')
    hashes = {}
    for key, path in _SOURCES.items():
        p.need(path.resolve().is_relative_to(_HERE), 'project control source escapes its tree')
        try:
            hashes[key] = repairs._sha(path.read_bytes())
        except OSError:
            raise p.Invalid('missing project control source') from None
    return hashes


_LOADED = _source_hashes(_HERE)


def _provider(domain):
    p.need(type(domain) is str and domain in _PROVIDERS, 'unknown project domain')
    return _PROVIDERS[domain]


def files(domain):
    """Return the ordered public policy inventory, independently of the oracle."""
    inventory = _provider(domain).FILES
    p.need(type(inventory) is dict, 'invalid project inventory')
    return inventory.copy()


def required(domain, name):
    """Return the declared file closure for diagnostics, not context selection."""
    oracle = _provider(domain).REQUIRED
    p.need(type(oracle) is dict and type(name) is str and name in oracle, 'unknown project task')
    names = oracle[name]
    p.need(type(names) is tuple and all(type(path) is str for path in names), 'invalid project oracle entry')
    return names


def _records(problems, seen):
    p.need(type(problems) is tuple and len(problems) == len(_KINDS), 'incomplete project roster')
    records = []
    for problem in problems:
        p.need(type(problem) is tuple and len(problem) == 7 and type(problem[0]) is str,
               'invalid project problem')
        name = problem[0]
        p.need(name not in seen, 'reused project task name')
        seen.add(name)
        records.append(power._fixture(name, problem))
    return tuple(records)


@lru_cache(maxsize=1)
def suites():
    seen = set()
    return {domain: _records(module.PROBLEMS, seen) for domain, module in _PROVIDERS.items()}


def _expression(node, dependencies, *, arithmetic=False):
    if isinstance(node, ast.Constant):
        value = node.value
        p.need(value is None or type(value) in (str, bytes, int, bool)
               or (type(value) is float and math.isfinite(value)), 'invalid project policy literal')
    elif isinstance(node, ast.Name) and arithmetic:
        dependencies.add(node.id)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, _BINARY):
        _expression(node.left, dependencies, arithmetic=True)
        _expression(node.right, dependencies, arithmetic=True)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, _UNARY):
        _expression(node.operand, dependencies, arithmetic=True)
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for item in node.elts:
            _expression(item, dependencies)
    elif isinstance(node, ast.Dict) and all(key is not None for key in node.keys):
        for item in (*node.keys, *node.values):
            _expression(item, dependencies)
    else:
        p.need(False, 'unsupported project policy expression')


def _definitions(inventory):
    """Independently verify the deliberately restricted virtual project namespace."""
    p.need(type(inventory) is dict and 8 <= len(inventory) <= 12, 'invalid project inventory size')
    owners, paths = {}, {}
    for filename, text in inventory.items():
        p.need(type(filename) is str and _FILENAME.fullmatch(filename) and type(text) is str,
               'invalid project policy file')
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            raise p.Invalid('invalid project policy syntax') from None
        p.need(tree.body, 'empty project policy file')
        same_file = set()
        prior = None
        for stmt in tree.body:
            p.need(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                   and isinstance(stmt.targets[0], ast.Name), 'invalid project policy assignment')
            name = stmt.targets[0].id
            p.need(_SYMBOL.fullmatch(name) and name not in owners, 'ambiguous project policy binding')
            dependencies = set()
            _expression(stmt.value, dependencies)
            p.need(dependencies <= owners.keys() and dependencies.isdisjoint(same_file),
                   'project policy dependency is not in an earlier file')
            direct = {owners[dep] for dep in dependencies}
            p.need(prior is None or direct == prior, 'inconsistent bindings within project policy file')
            prior = direct
            owners[name] = filename
            paths[name] = {filename}.union(*(paths[dep] for dep in dependencies))
            same_file.add(name)
    return paths


def _oracle(inventory, problems, oracle):
    paths = _definitions(inventory)
    p.need(type(oracle) is dict and oracle.keys() == {problem[0] for problem in problems},
           'project oracle roster drift')
    transitive = set()
    for kind, (name, contract, gold, broken, _, _, near) in zip(_KINDS, problems, strict=True):
        tokens = set(_SYMBOL.findall(contract))
        refs = tokens & paths.keys()
        p.need(all('_' not in tok or tok in refs for tok in tokens), 'undefined public policy symbol')
        p.need(all(paths.keys().isdisjoint(_SYMBOL.findall(code)) for code in (gold, broken, near)),
               'policy symbol leaked into project function')
        needed = set().union(*(paths[ref] for ref in refs))
        ordered = tuple(filename for filename in inventory if filename in needed)
        declared = oracle[name]
        p.need(type(declared) is tuple and all(type(path) is str for path in declared) and declared == ordered,
               'project oracle disagrees with public dependencies')
        p.need((kind == 'local' and not needed) or (kind == 'direct' and len(needed) == 1)
               or (kind == 'transitive' and len(refs) == 1 and 2 <= len(needed) < len(inventory)),
               'wrong project dependency stratum')
        if kind == 'transitive':
            p.need(declared not in transitive, 'reused transitive project dependency chain')
            transitive.add(declared)


def _coverage(inventory, expected, selected):
    p.need(type(selected) is tuple and all(type(path) is str for path in selected),
           'invalid project selection type')
    chosen = set(selected)
    p.need(selected == tuple(path for path in inventory if path in chosen), 'invalid project selection order')
    missing = sum(path not in chosen for path in expected)
    fallback = len(selected) == len(inventory)
    return dict(exact=selected == expected and not fallback, full_fallbacks=int(fallback),
                missing_files=missing, extra_files=len(chosen) - len(expected) + missing,
                selected_files=len(chosen))


def _freeze(source):
    hashes = _source_hashes(source)
    p.need(hashes == _LOADED, 'project control source drift')
    projects = suites()
    plan, contexts = [], {}
    for domain, group in projects.items():
        module = _PROVIDERS[domain]
        inventory = files(domain)
        _oracle(inventory, module.PROBLEMS, module.REQUIRED)
        rows, contexts[domain] = [], []
        for kind, record in zip(_KINDS, group, strict=True):
            base = record.primary
            selected = closure.select(base.task.prompt, base.broken, inventory)
            expected = required(domain, base.task.name)
            contexts[domain].append(_coverage(inventory, expected, selected))
            rows.append((kind, base.task.name, p.digest(base.task.prompt), base.source_sha256,
                         p.digest(base.broken), p.digest(record.near_miss), expected, selected,
                         [(repairs._sha(f.cases), f.outputs_sha256) for f in (base, record.holdout)]))
        plan.append((domain, [(name, p.digest(text)) for name, text in inventory.items()], rows))
    return dict(source_sha256=hashes, plan_sha256=p.digest(plan)), projects, contexts


def manifest(source: Path) -> dict:
    """Bind sources, suites, the diagnostic oracle and the ordered frozen choices."""
    return _freeze(source)[0]


def _summary(records, grades, contexts):
    result = power._summary(grades)
    result.update(primary_cases=sum(record.primary_count for record in records),
                  holdout_cases=sum(record.holdout_count for record in records),
                  gold_primary_pass=sum(grade['gold']['primary']['ok'] for grade in grades),
                  gold_holdout_pass=sum(grade['gold']['holdout']['ok'] for grade in grades),
                  exact_contexts=sum(row['exact'] for row in contexts),
                  **{field: sum(row[field] for row in contexts)
                     for field in ('full_fallbacks', 'missing_files', 'extra_files', 'selected_files')})
    result['screen'] &= result['exact_contexts'] == result['tasks']
    return result


def study(source: Path) -> dict:
    """Run all isolated grades; a failed context choice never counts as a pass."""
    frozen, projects, contexts = _freeze(source)
    domains, records, grades, choices = {}, [], [], []
    for domain, group in projects.items():
        verdicts = [power.grade_fixture(record) for record in group]
        context = contexts[domain]
        strata = {}
        for start in range(0, len(group), 2):
            pair = slice(start, start + 2)
            strata[_KINDS[start]] = _summary(group[pair], verdicts[pair], context[pair])
        domains[domain] = dict(**_summary(group, verdicts, context), strata=strata)
        records.extend(group)
        grades.extend(verdicts)
        choices.extend(context)
    return dict(**frozen, **_summary(records, grades, choices), domains=domains)
