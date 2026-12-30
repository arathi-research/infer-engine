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
    study = root / "study"
    logits = root / "study.logits"
    native.touch()
    ple.touch()
    request = {"prompt": "hello", "max_tokens": 1}
    batch.write_text(json.dumps([request]), encoding="utf-8")
    model = ("--native", native, "--ple-gguf", ple)
    inputs = (*model, "--requests-file", batch)
    guarded = (*inputs, "--guarded")
    capture = ("--boundary-file", trace, "--boundary-id", "a" * 64)
    observed = (*guarded, *capture)
    cache = ("--session-cache-mib", "512")

    def rejected(*args, expected=b"", deny=b"", override=None, occupied_logits=False, error=None):
        result = subprocess.run([binary, "--pack", pack, *map(str, args)],
                                input=deny, capture_output=True, timeout=30,
                                env=env if override is None else env | override)
        assert result.returncode == 1 and result.stdout == expected, (args, result.stderr, result.stdout)
        if expected:
            assert b"guard grant" in result.stderr, result.stderr
        if error is not None:
            assert error in result.stderr, (args, result.stderr)
        assert not os.path.lexists(trace)
        assert not os.path.lexists(head)
        assert not os.path.lexists(study)
        if not occupied_logits:
            assert not os.path.lexists(logits)

    override_error = b"disallow STRATA_ environment overrides"

    def reject_default_overrides(*args):
        # The own-only CUDA SDK supplies this default when the user does not name it.
        for value in ("1", "0", ""):
            rejected(*args, override={"STRATA_PF_FUSED": value}, error=override_error)

    full = ("--expert-slots", "10240")
    auto = ("--expert-slots", "auto")
    rejected(*observed, *full)
    rejected(*observed, *auto)
    study_args = ("--study-file", study, "--study-id", "a" * 64)
    if not diagnostic:
        batched = ("--prefill-mode", "batched")
        rejected("--tokenize", *auto, "--prompt", "hello")
        for workers in ("1", "12", "14"):
            rejected(*guarded, *auto, "--workers", workers)
        for key in ("STRATA_VHEAD_BITPLANE", "STRATA_PREFILL_CPU_SHARE", "STRATA_UNKNOWN"):
            rejected(*guarded, *auto, override={key: "1"}, error=override_error)
        reject_default_overrides(*guarded, *auto)
        for mode in ("verifier", "batched"):
            for extra in ((), study_args):
                for deny in (b"", b"X"):
                    rejected(*guarded, *auto, *extra, "--prefill-mode", mode, expected=b"R", deny=deny)
        rejected(*guarded, *full, expected=b"R")
        rejected(*guarded, *batched, expected=b"R")
        rejected(*guarded, *batched, *full, error=b"batched prefill does not support full expert residency")
        rejected(*guarded, *study_args, *full)
        rejected(*guarded, *study_args, *batched, *full)
        rejected(*guarded, *study_args, *capture)
        rejected(*guarded, *capture, *batched)
        rejected(*guarded, "--study-file", study)
        rejected(*guarded, "--study-id", "a" * 64)
        rejected(*inputs, *study_args)
        rejected("--tokenize", "--requests-file", batch, *study_args)
        rejected("--tokenize", "--prefill-mode", "batched")
        rejected(*guarded, "--prefill-mode", "other")
        for binding in ("", "a" * 63, "A" * 64, "g" * 64):
            rejected(*guarded, "--study-file", study, "--study-id", binding)
        alias = root / "alias"
        alias.symlink_to(root, target_is_directory=True)
        for path in ("", native, root / "missing" / "study", alias / "study"):
            rejected(*guarded, "--study-file", path, "--study-id", "a" * 64)
        for key in ("STRATA_VHEAD_BITPLANE", "STRATA_PREFILL_CPU_SHARE", "STRATA_UNKNOWN"):
            rejected(*guarded, *study_args, override={key: "1"}, error=override_error)
        reject_default_overrides(*guarded, *study_args, *batched)
        logits.write_bytes(b"existing")
        rejected(*guarded, *study_args, occupied_logits=True)
        assert logits.read_bytes() == b"existing"
        logits.unlink()
        logits.symlink_to(head)
        rejected(*guarded, *study_args, occupied_logits=True)
        assert logits.is_symlink()
        logits.unlink()
        for mode in ("verifier", "batched"):
            rejected(*guarded, *study_args, "--prefill-mode", mode, expected=b"R")

        batch.write_text(json.dumps([request] * 33), encoding="utf-8")
        rejected(*guarded, *study_args, error=b"study batch exceeds request limit")
        batch.write_text(json.dumps([dict(request, max_tokens=256)] * 32), encoding="utf-8")
        rejected(*guarded, *study_args, expected=b"R")  # Exactly 32 requests and 8192 picks.
        batch.write_text(json.dumps([dict(request, max_tokens=4096),
                                     dict(request, max_tokens=4097)]), encoding="utf-8")
        rejected(*guarded, *study_args, error=b"study batch exceeds pick limit")
        batch.write_text(json.dumps([dict(request, max_tokens=8193)]), encoding="utf-8")
        rejected(*guarded, *study_args, error=b"study batch exceeds pick limit")
        rejected(*guarded, *study_args, "--context", "256", expected=b"R")  # Cap picks by context.

        typed = dict(request, op="reuse", owner="o", workspace="w", revision="r",
                     share="s", branch="b", generation=1, cut=1)
        batch.write_text(json.dumps([dict(typed, max_tokens=256)] * 32), encoding="utf-8")
        for key in ("STRATA_VHEAD_BITPLANE", "STRATA_PREFILL_CPU_SHARE", "STRATA_UNKNOWN"):
            rejected(*guarded, *cache, override={key: "1"}, error=override_error)
        reject_default_overrides(*guarded, *cache)
        rejected(*guarded, *cache, "--prefill-mode", "verifier", expected=b"R")

        first = (*guarded, "--context", "262144", "--workers", "13", "--expert-slots", "8192",
                 *cache, "--session-gdn", "host", "--session-first")
        for key in ("STRATA_VHEAD_BITPLANE", "STRATA_PREFILL_CPU_SHARE", "STRATA_UNKNOWN"):
            rejected(*first, override={key: "1"}, error=override_error)
        reject_default_overrides(*first)
        return
    rejected(*observed, *cache, error=b"unknown option: --session-cache-mib")
    rejected("--tokenize", "--requests-file", batch, *cache, error=b"unknown option: --session-cache-mib")
    for mode in ("host", "device"):
        rejected(*observed, "--session-gdn", mode, error=b"unknown option: --session-gdn")
    rejected(*observed, "--session-first", error=b"unknown option: --session-first")
    rejected("--tokenize", "--prompt", "hello", "--session-first", error=b"unknown option: --session-first")
    rejected(*observed, "--prefill-mode", "verifier")
    rejected(*observed, *study_args)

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
        rejected(*observed, override={key: "1"}, error=override_error)
    reject_default_overrides(*observed)
    reject_default_overrides("--tokenize", "--prompt", "hello")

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
