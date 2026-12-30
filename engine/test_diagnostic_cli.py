#!/usr/bin/env python3
"""Exercise only rejected arguments and denied first grants. Never send R."""
import json
import os
import pathlib
import subprocess
import sys
import tempfile


def check(binary, pack, root, diagnostic):
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    native, ple = root / "native", root / "ple"
    batch, trace = root / "requests.json", root / "boundary"
    head = root / "boundary.head"
    native.touch()
    ple.touch()
    request = {"prompt": "hello", "max_tokens": 1}
    batch.write_text(json.dumps([request]), encoding="utf-8")
    model = ("--native", native, "--ple-gguf", ple)
    inputs = (*model, "--requests-file", batch)
    guarded = (*inputs, "--guarded")
    capture = ("--boundary-file", trace, "--boundary-id", "a" * 64)
    observed = (*guarded, *capture)

    def rejected(*args, expected=b"", deny=b"", override=None):
        result = subprocess.run([binary, "--pack", pack, *map(str, args)],
                                input=deny, capture_output=True, timeout=30,
                                env=env if override is None else env | override)
        assert result.returncode == 1 and result.stdout == expected, (args, result.stderr, result.stdout)
        if expected:
            assert b"guard grant" in result.stderr, result.stderr
        assert not os.path.lexists(trace)
        assert not os.path.lexists(head)

    full = ("--expert-slots", "10240")
    rejected(*observed, *full)
    if not diagnostic:
        rejected(*guarded, *full, expected=b"R")
        return

    rejected(*model, "--prompt", "hello")
    rejected(*inputs)
    rejected(*inputs, *capture)
    rejected(*guarded)
    rejected(*guarded, *capture[:2])
    rejected(*guarded, *capture[2:])
    rejected(*guarded, *capture[:-1], "A" * 64)
    rejected("--tokenize", "--requests-file", batch, *capture)
    rejected("--tokenize", *observed)
    for key, value in (("--context", "8192"), ("--expert-slots", "4095"), ("--workers", "12")):
        rejected(*observed, key, value)
    for key in ("STRATA_VHEAD_BITPLANE", "STRATA_ADMIT_MERGE_FIRST"):
        rejected(*observed, override={key: "1"})

    # The boundary itself is free, but its derived .head destination is not.
    conflict = root / "occupied"
    companion = root / "occupied.head"
    occupied = (*guarded, "--boundary-file", conflict, *capture[2:])
    companion.write_bytes(b"existing")
    rejected(*occupied)
    assert companion.read_bytes() == b"existing" and not os.path.lexists(conflict)
    companion.unlink()
    companion.symlink_to(head)
    rejected(*occupied)
    assert companion.is_symlink() and not os.path.lexists(conflict)

    for invalid in ({"prompt": "", "max_tokens": 1}, {"prompt": "hello", "max_tokens": True},
                    {"prompt": "hello", "max_tokens": 8192}):
        batch.write_text(json.dumps([request, invalid]), encoding="utf-8")
        rejected(*observed)
    batch.write_text(json.dumps([request]), encoding="utf-8")
    for deny in (b"", b"X"):
        rejected(*observed, "--context", "262144", "--expert-slots", "4096", "--workers", "13",
                 expected=b"R", deny=deny)


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: test_diagnostic_cli.py NATIVE_DIAGNOSTIC REFERENCE PACK [INFER_ENGINE]")
    native, reference, pack, *regular = sys.argv[1:]
    for index, binary in enumerate((native, reference, *regular)):
        with tempfile.TemporaryDirectory() as directory:
            check(binary, pack, pathlib.Path(directory), diagnostic=index < 2)


if __name__ == "__main__":
    main()
