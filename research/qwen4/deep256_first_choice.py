"""Pre-request selectors evaluated on the independent hard repair panels."""
import ast

import deep256_dual_inputs as inputs
import deep256_hard_controls as controls
import deep256_hard_score as score
from deep256_panel import need

_DOMAINS = ('dispatch', 'settlement')
_STARTS = ('S1', 'S2')
_DECISIONS = (ast.If, ast.IfExp, ast.For, ast.While, ast.comprehension, ast.ExceptHandler)


def _choices(suites):
    need(type(suites) is dict and tuple(suites) == _DOMAINS, 'invalid hard suites')
    choices = {}
    for domain, records in suites.items():
        need(len(records) == 6, 'invalid hard suite size')
        choices[domain] = {}
        for record in records:
            name = record.primary.task.name
            source = record.primary.broken
            need(type(name) is str and name not in choices[domain] and
                 type(source) is str and bool(source.strip()), 'invalid broken function')
            try:
                tree = ast.parse(source)
            except (SyntaxError, ValueError, TypeError):
                need(False, 'invalid broken function syntax')
            functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
            need(len(functions) == 1, 'invalid broken function shape')
            choices[domain][name] = sum(isinstance(node, _DECISIONS) for node in ast.walk(functions[0])) >= 8
    return choices


def _view(tasks, full):
    paths = {name: score.calls(task, 'eager' if full[name] else 'insured')
             for name, task in tasks.items()}
    rows = [row for path in paths.values() for row in path]
    final = {name: path[-1] for name, path in paths.items()}
    summary = dict(cases=len(paths), full_first=sum(full.values()), calls=len(rows),
                   extra_calls=sum(len(path) - 1 for path in paths.values()),
                   max_calls=sum(2 if full[name] else 3 for name in paths),
                   prompt=sum(row['n'] for row in rows),
                   extra_prompt=sum(row['n'] for path in paths.values() for row in path[1:]),
                   output=sum(row['out'] for row in rows),
                   verified=sum(row['verified'] for row in final.values()),
                   primary=sum(row['primary'] for row in final.values()),
                   independent_failures=sum(row['holdout'] is False for row in final.values()),
                   hidden_only=sum(row['primary'] and row['holdout'] is False for row in final.values()))
    return summary, final


def _contrast(control, trial):
    base, old = control
    item, new = trial
    need(old.keys() == new.keys() and base['prompt'] > 0, 'invalid paired comparison')
    lost = sum(old[k]['verified'] and not new[k]['verified'] for k in old)
    gained = sum(not old[k]['verified'] and new[k]['verified'] for k in old)
    return dict(lost=lost, gained=gained,
                changed_repairs=sum(old[k]['answer'] != new[k]['answer'] for k in old),
                prompt_saving=1 - item['prompt'] / base['prompt'],
                preserves=lost == 0, saves_quarter=4 * item['prompt'] <= 3 * base['prompt'])


def _evaluate(groups, suites):
    chosen = _choices(suites)
    need(type(groups) is dict and set(groups) == set(_STARTS), 'invalid starts')
    domains = {}
    for domain in _DOMAINS:
        views, disagreement = {}, {}
        for start in _STARTS:
            need(domain in groups[start], 'missing hard domain')
            tasks = groups[start][domain]
            need(type(tasks) is dict and tasks.keys() == chosen[domain].keys(), 'hard roster mismatch')
            length = {name: task['short']['n'] >= 512 for name, task in tasks.items()}
            selectors = dict(first_choice=chosen[domain], length=length,
                             eager={name: True for name in tasks},
                             insured={name: False for name in tasks})
            views[start] = {key: _view(tasks, selection) for key, selection in selectors.items()}
            disagreement[start] = {
                key: sum(selectors['first_choice'][name] != selection[name] for name in tasks)
                for key, selection in selectors.items() if key != 'first_choice'}
        comparisons = {}
        for start in _STARTS:
            comparisons[start] = {}
            for selector in ('first_choice', 'length'):
                comparisons[start][selector] = {
                    control: {ref: _contrast(views[ref][control], views[start][selector])
                              for ref in _STARTS}
                    for control in ('eager', 'insured')}
            comparisons[start]['selector_disagreement'] = disagreement[start]
            comparisons[start]['selectors'] = _contrast(views[start]['length'], views[start]['first_choice'])
        passed = all(comparisons[start]['first_choice']['eager'][ref]['preserves'] and
                     comparisons[start]['first_choice']['eager'][ref]['saves_quarter']
                     for start in _STARTS for ref in _STARTS)
        domains[domain] = dict(starts={start: {name: view[0] for name, view in views[start].items()}
                                      for start in _STARTS}, comparisons=comparisons, screen=passed)
    return dict(domains=domains, screen=all(value['screen'] for value in domains.values()))


def study(source):
    groups, timing, evidence = inputs.hard(source)
    need(timing is False, 'timing must be disabled')
    result = _evaluate(groups, controls.suites())
    result['evidence_sha256'] = evidence
    return result
