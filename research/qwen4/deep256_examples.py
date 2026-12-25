"""Recalculate example tables from a completed deep256 arm, without changing its raw score."""
import argparse
import ast
import json
from pathlib import Path
import re

import deep256_panel as p


def _parse(text, name, inputs):
    p.need(len(text) <= 32768, 'oversize reply')
    match = re.fullmatch(r'(\s*```(?:python|py)\s*\n(.*?)\n```\s*```json\s*\n)(.*?)(\n```\s*)',
                         text, re.I | re.S)
    p.need(match and len(match[2]) <= 8192, 'expected function and table')
    rows = p._json(match[3])
    p.need(isinstance(rows, list) and len(rows) == len(inputs) and all(
        isinstance(row, list) and len(row) == 2 and type(row[1]) is int
        and isinstance(row[0], list) and all(type(x) is int for x in row[0]) and row[0] == list(case)
        for row, case in zip(rows, inputs)), f'{name}: malformed or reordered examples')

    return match, rows


def _render(match, rows):
    return match[1] + json.dumps(rows, separators=(',', ':')) + match[4]


def assist(text, name, args, inputs):
    """Recompute the supplied table. Consistency does not establish function correctness."""
    p.need(len(inputs) == 32 and all(len(case) == len(args) and all(
        type(x) is int and x.bit_length() <= 96 for x in case) for case in inputs), 'invalid public inputs')
    match, rows = _parse(text, name, inputs)
    try:
        root = ast.parse(match[2].strip())
        p.need(len(root.body) == 1 and sum(1 for _ in ast.walk(root)) <= 320, 'invalid module')
        fn = root.body[0]
        p.need(isinstance(fn, ast.FunctionDef) and fn.name == name and not fn.decorator_list
               and not getattr(fn, 'type_params', ()), 'invalid definition')
        spec = fn.args
        p.need(not (spec.posonlyargs or spec.vararg or spec.kwonlyargs or spec.kwarg or spec.defaults)
               and tuple(a.arg for a in spec.args) == args and all(
                   a is None or isinstance(a, ast.Name) and a.id == 'int'
                   for a in [fn.returns, *(x.annotation for x in spec.args)]), 'invalid signature')
        # Reject unsupported syntax even on paths that no public input takes.
        for stmt in fn.body:
            for node in ast.walk(stmt):
                p.need(type(node) in _LANGUAGE, 'unsupported syntax')
                if isinstance(node, ast.Call):
                    p.need(isinstance(node.func, ast.Name) and node.func.id in ('abs', 'min', 'max')
                           and not node.keywords, 'unsupported call')
        for row in rows:
            value = p.panel.block(fn.body, dict(zip(args, row[0])))
            p.need(type(value) is int, 'expected an integer result')
            row[1] = value
    except (ArithmeticError, KeyError, ValueError, TypeError, SyntaxError, RecursionError):
        raise p.Invalid('invalid integer program') from None
    return _render(match, rows)


_LANGUAGE = {ast.Return, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.If, ast.Name, ast.Load, ast.Store,
             ast.Constant, ast.BinOp, ast.UnaryOp, ast.UAdd, ast.USub, ast.Not, ast.IfExp, ast.Compare,
             ast.BoolOp, ast.And, ast.Or, ast.Call, ast.Tuple, ast.List, *p.panel.BIN, *p.panel.CMP}


def calculate(text, task):
    """Repair arithmetic only. Never substitute reference answers or fix incorrect code."""
    solved, detail = p.grade_holdout(text, task)
    name, args, _, cases, _ = task
    p.need(detail.get('passed') == len(cases), f'{name}: function failed verification')
    match, rows = _parse(text, name, cases[:32])
    fn, = ast.parse(match[2].strip()).body
    outputs = [p.panel.block(fn.body, dict(zip(args, case))) for case in cases]
    p.need(p.digest(outputs) == detail['outputs_sha256'], f'{name}: interpreter mismatch')
    changed = []
    for i, row in enumerate(rows):
        if row[1] != outputs[i]:
            changed.append(i)
            row[1] = outputs[i]
    answer = _render(match, rows)
    p.need(p.grade_holdout(answer, task)[0], f'{name}: recalculated examples failed independent grading')
    return dict(raw_solved=solved, raw_sha256=p.digest(text), corrected_indices=changed,
                examples=len(rows), verified_answer=answer)


def replies(arm, result, tasks):
    wanted = {result['fingerprints']['holdout-'+name]['content']: name for name in tasks}
    answers = {}
    with (arm / 'answers.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            name = wanted.get(p.digest(row['content']))
            if name is None:
                continue
            p.need(row['finish'] == 'stop' and not row['tool_name'] and not row['tool_args']
                   and name not in answers, f'{name}: incomplete or duplicate answer')
            answers[name] = row['content']
    p.need(answers.keys() == tasks.keys(), 'missing or changed holdout answers')
    return answers


def report(arm):
    result = json.loads((arm / 'result.json').read_text())
    tasks = p._holdouts()
    tables = {}
    for name, text in replies(arm, result, tasks).items():
        table = calculate(text, tasks[name])
        p.need(result['holdouts'][name]['solved'] is table['raw_solved'], f'{name}: raw score drift')
        tables[name] = table
    return tables


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', type=Path, help='directory containing result.json and answers.jsonl')
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.arm), indent=2))
    except (p.Invalid, OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
