import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("solution", "/work/chunks.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
for xs, n, expected in [([], 3, []), ([1,2,3,4,5], 2, [[1,2],[3,4],[5]]), ([1,2],1,[[1],[2]]), ([1,2],9,[[1,2]]), ([0,0,1],2,[[0,0],[1]])]:
    before = xs.copy()
    assert m.chunks(xs, n) == expected
    assert xs == before, "input mutated"
for n in (0, -1):
    try:
        m.chunks([1,2], n)
    except ValueError as exc:
        assert str(exc) == "n must be positive"
    else:
        raise AssertionError("expected ValueError")
print("PASS C01")
