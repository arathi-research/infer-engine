#!/usr/bin/env python3
"""Exercise the C++ generation/writer and Python replay with synthetic CPU steps."""

import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

from native_boundary import binding_id, validate_trace


# Frozen independently of both the C++ output and the binding implementation.
BINDING = "90cd98b0996dd15301a40c1bcc2b115ffa33b09714156b44711abca241aeda84"
SPEC = {
    "source": "a" * 40, "binary": "b" * 64, "model": "c" * 64, "policy": "d" * 64,
    "context": 20, "residency": [[1, 3, 5, 7] for _ in range(40)],
    "requests": [{"prompt_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 248044], "max_tokens": 3}],
}


def rejected(label, spec, data, rows):
    try:
        validate_trace(spec, data, rows)
    except ValueError:
        return
    raise AssertionError(f"accepted {label}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_native_bridge.py TEST_BOUNDARY_BRIDGE")
    assert binding_id(SPEC) == BINDING
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "boundary.jsonl"
        output = subprocess.run([sys.argv[1], path, BINDING], check=True, stdout=subprocess.PIPE)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        data = path.read_bytes()
    rows = [json.loads(line) for line in output.stdout.splitlines()]
    assert rows == [{"text": "<10><11><12>", "ids": [10, 11, 12], "prompt_tokens": 10,
                     "completion_tokens": 3, "finish_reason": "length", "stop_id": None}]
    windows, = validate_trace(SPEC, data, rows)
    assert [(w["position"], w["width"]) for w in windows] == [(0, 8), (8, 2), (10, 1), (11, 1)]
    assert [w["picks"] for w in windows] == [[2, 3, 4, 5, 6, 7, 8, 9], [10, 10], [11], [12]]
    assert [w["inputs"] for w in windows[2:]] == [[10], [11]]
    ranks = "00000101000201030004010500060107"
    for window in windows:
        assert window["routes"] == ranks * (40 * window["width"])
    lines = data.splitlines(keepends=True)
    fence = json.loads(lines[-2])
    assert (fence["committed"], fence["pending"]) == (12, 12)

    rejected("different policy", {**SPEC, "policy": "e" * 64}, data, rows)
    rejected("wrong pending output", SPEC, data, [{**rows[0], "ids": [10, 11, 13]}])
    misplaced = data.replace(ranks.encode(), ("0100" + ranks[4:]).encode(), 1)
    rejected("CPU expert marked GPU", SPEC, misplaced, rows)
    rejected("missing fence", SPEC, b"".join(lines[:-2] + lines[-1:]), rows)
    rejected("unterminated close", SPEC, data[:-1], rows)


if __name__ == "__main__":
    main()
