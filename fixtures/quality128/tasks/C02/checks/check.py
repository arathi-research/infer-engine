import ast
import sys
from pathlib import Path
sys.path.insert(0, "/work")
for filename in ("calc.py", "cli.py", "report.py"):
    tree = ast.parse(Path("/work", filename).read_text())
    for node in ast.walk(tree):
        assert not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "add_tax"), "old definition"
        assert not (isinstance(node, ast.Name) and node.id == "add_tax"), "old name"
        assert not (isinstance(node, ast.Attribute) and node.attr == "add_tax"), "old attribute"
        assert not (isinstance(node, ast.alias) and (node.name == "add_tax" or node.asname == "add_tax")), "old import"
        if filename == "calc.py":
            assert not (isinstance(node, ast.Constant) and isinstance(node.value, float)), "float literal"
            assert not isinstance(node, ast.Div), "true division"
import calc
import cli
import report
assert not hasattr(calc, "add_tax"), "old alias"
for cents, bp, expected in [(100,825,108),(1,5000,2),(1,4999,1),(0,825,0),(10000,0,10000),(100000001,825,108250001)]:
    assert calc.total_with_tax(cents, bp) == expected
    assert cli.render(cents, bp) == str(expected)
    assert report.row(cents, bp) == {"total_cents": expected}
print("PASS C02")
