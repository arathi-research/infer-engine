"""Conservative whole-file context selection for a closed Python snapshot."""
import ast
import builtins
from graphlib import TopologicalSorter
import re
import symtable
from pathlib import Path

from deep256_panel import need


_DYNAMIC = {'eval', 'exec', 'compile', '__import__', 'globals', 'locals', 'vars', 'getattr', 'setattr', 'delattr', 'dir'}
_BUILTINS = set(dir(builtins)) - _DYNAMIC
_SYMBOL = re.compile(r'\b[A-Za-z_][A-Za-z_0-9]*\b')
_UPPER = re.compile(r'[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\Z')
_BINDING = re.compile(r'[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*\Z')


def _names(node):
    args = node.args
    if (node.decorator_list or node.returns or getattr(node, 'type_params', ()) or
            any(arg and arg.annotation for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                                                   args.vararg, args.kwarg))):
        raise ValueError('unsupported function')
    for item in ast.walk(node):
        if isinstance(item, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef)):
            raise ValueError('unsupported code')
        if isinstance(item, ast.Name) and item.id in _DYNAMIC:
            raise ValueError('dynamic access')
        if isinstance(item, ast.Attribute) and item.attr.startswith('__'):
            raise ValueError('dynamic access')
    table = symtable.symtable(ast.unparse(node), '<source>', 'exec')
    result = set()

    def visit(scope):
        for symbol in scope.get_symbols():
            if symbol.is_referenced() and symbol.is_global():
                result.add(symbol.get_name())
        for child in scope.get_children():
            visit(child)
    visit(table)
    return result


def _assignment_names(node):
    # Parse constant expressions, including unit conversions, without evaluating them.
    allowed = (ast.Constant, ast.Load, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.UnaryOp,
               ast.UAdd, ast.USub, ast.Invert, ast.BinOp, ast.Add, ast.Sub, ast.Mult,
               ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr)
    names = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Name):
            names.add(item.id)
        elif not isinstance(item, allowed):
            raise ValueError('unsupported assignment')
    return names


def _index(files):
    index = {}
    for path, text in files.items():
        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, ast.FunctionDef):
                name = node.name
                dependencies = _names(node)
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and
                  isinstance(node.targets[0], ast.Name) and _BINDING.fullmatch(node.targets[0].id)):
                name = node.targets[0].id
                dependencies = _assignment_names(node.value)
            else:
                raise ValueError('unsupported binding')
            if name in index:
                raise ValueError('duplicate binding')
            index[name] = (path, dependencies)
    return index


def select(instructions: str, broken: str, files: dict[str, str]) -> tuple[str, ...]:
    """Return files in snapshot order, or the whole snapshot on uncertainty."""
    full = tuple(files)
    try:
        index = _index(files)
        tree = ast.parse(broken)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise ValueError('expected one function')
        seeds = _names(tree.body[0])
        for token in _SYMBOL.findall(instructions):
            if token in index:
                seeds.add(token)
            elif _UPPER.fullmatch(token):
                raise ValueError('unresolved instruction symbol')
        # Validate even unselected files. Then walk dependents before dependencies:
        # only names reached from the target contribute context.
        if seeds - index.keys() - _BUILTINS:
            return full
        graph = TopologicalSorter()
        for name, (_, deps) in index.items():
            if deps - index.keys() - _BUILTINS:
                return full
            graph.add(name, *deps)
        selected = set()
        for name in reversed(tuple(graph.static_order())):
            if name in seeds and name in index:
                path, dependencies = index[name]
                selected.add(path)
                seeds.update(dependencies)
        return tuple(path for path in files if path in selected)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return full


def _function(source, name):
    text = source.read_text(encoding='utf-8')
    tree = ast.parse(text)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    need(len(nodes) == 1, 'missing public function')
    segment = ast.get_source_segment(text, nodes[0])
    need(bool(segment), 'missing function source')
    return segment + '\n'


def study(source: Path) -> dict:
    """Measure declared dependency recall and source-byte savings on public code."""
    source = Path(source)
    try:
        first = _function(source / 'deep256_repeat.py', 'first_difference')
        compare = _function(source / 'deep256_split.py', 'compare')
        bounds = _function(source / 'deep256_bounds.py', 'bounds')
    except (OSError, UnicodeError, SyntaxError):
        need(False, 'invalid public source')
    cases = [
        ('', compare, {'difference': first, 'bounds': bounds}, {'difference'}),
        ('Consult first_difference for comparison.', bounds,
         {'comparison': compare, 'difference': first, 'bounds': bounds}, {'difference'}),
        ('Use compare for comparison.', bounds,
         {'comparison': compare, 'difference': first, 'bounds': bounds}, {'comparison', 'difference'}),
    ]
    total = used = 0
    recalled = True
    for instructions, broken, files, expected in cases:
        selected = select(instructions, broken, files)
        recalled &= expected.issubset(selected)
        total += sum(len(text.encode('utf-8')) for text in files.values())
        used += sum(len(files[name].encode('utf-8')) for name in selected)
    need(total > 0, 'empty source evidence')
    return dict(screen=recalled and used * 4 <= total * 3, cases=len(cases),
                declared_recalled=recalled, included_bytes=used, snapshot_bytes=total)
