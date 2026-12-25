"""Run only via quality_sandbox. The reference answers never enter this mount."""
import ast
import builtins
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import signal
from statistics import median
from types import SimpleNamespace


# Defense in depth, not a substitute for OS isolation. No imports, ambient
# modules, frame access, output primitives, exception handlers or module code.
BUILTINS = {key: getattr(builtins, key) for key in (
    'abs', 'all', 'any', 'bool', 'bytes', 'dict', 'enumerate', 'float', 'int', 'isinstance', 'iter',
    'len', 'list', 'map', 'max', 'min', 'next', 'range', 'reversed', 'round', 'set', 'sorted', 'str',
    'sum', 'tuple', 'zip', 'ValueError')}
METHODS = {'append', 'copy', 'decode', 'encode', 'endswith', 'extend', 'fspath', 'get', 'items',
           'keys', 'setdefault', 'sort', 'startswith', 'update', 'values'}
LANGUAGE = (ast.Return, ast.Assign, ast.AugAssign, ast.If, ast.For, ast.While, ast.Continue, ast.Break,
            ast.Expr, ast.Pass, ast.Raise, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Dict, ast.Set,
            ast.Tuple, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare, ast.IfExp, ast.operator,
            ast.boolop, ast.unaryop, ast.cmpop, ast.Subscript, ast.Slice, ast.Attribute, ast.Call,
            ast.keyword, ast.Starred, ast.Lambda, ast.arguments, ast.arg, ast.comprehension,
            ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)


def permitted(tree, suite):
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    fn = tree.body[0]
    args = fn.args
    if (fn.name != suite['name'] or fn.decorator_list or fn.returns or getattr(fn, 'type_params', ())
            or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults
            or any(arg.annotation for arg in args.args) or [a.arg for a in args.args] != suite['params']):
        return False
    for stmt in fn.body:
        for node in ast.walk(stmt):
            if not isinstance(node, LANGUAGE):
                return False
            if isinstance(node, ast.Name) and node.id.startswith('__'):
                return False
            if isinstance(node, ast.Attribute) and (node.attr not in METHODS or not isinstance(node.ctx, ast.Load)):
                return False
            if isinstance(node, ast.Call) and not isinstance(node.func, (ast.Name, ast.Attribute)):
                return False
    return True


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def json_value(v):
    if type(v) is list:
        return all(map(json_value, v))
    if type(v) is dict:
        return all(type(k) is str and json_value(item) for k, item in v.items())
    return v is None or type(v) in (str, bool, int, float)


def data_type(value):
    # Expose primitive type identity, not the metaclass constructor via type(int).
    if value is not None and type(value) not in (dict, list, str, bool, int, float, bytes, tuple, set):
        raise TypeError
    return type(value)


def evaluate(suite, source):
    try:
        tree = ast.parse(source)
        if not permitted(tree, suite):
            return 'definition'
        code = compile(tree, '<replacement>', 'exec')
    except (SyntaxError, ValueError, RecursionError, OverflowError, SyntaxWarning):
        return 'syntax'
    results = []
    for args in suite['inputs']:
        # No shared candidate state, including recursive references, across cases.
        scope = {'__builtins__': dict(BUILTINS, type=data_type), 'median': median, 'defaultdict': defaultdict,
                 'os': SimpleNamespace(fspath=os.fspath)}
        exec(suite['helpers'], scope)
        exec(code, scope)
        before = canonical(args)
        try:
            value = scope[suite['name']](*args)
        except ValueError as exc:
            results.append(['ValueError', str(exc)])
        else:
            if not json_value(value):
                return 'result-type'
            results.append(['return', value])
        if not json_value(args) or canonical(args) != before:
            return 'mutation'
    return 'outputs:' + hashlib.sha256(canonical(results).encode()).hexdigest()


def timeout(*_):
    raise TimeoutError


def main():
    suite = json.loads(Path('/input/cases.json').read_text())
    source = Path('/input/replacement.txt').read_text()
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(3)
    try:
        outcome = evaluate(suite, source)
    except TimeoutError:
        outcome = 'timeout'
    except (ArithmeticError, AttributeError, LookupError, MemoryError, NameError, RuntimeError,
            StopIteration, TypeError, ValueError, Warning):
        outcome = 'exception'
    finally:
        signal.alarm(0)
    print(outcome)


if __name__ == '__main__':
    main()
