#!/usr/bin/env python3
import json
import pathlib
import subprocess
import sys
import tempfile


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_cli.py BINARY PACK")
    binary, pack = sys.argv[1:]

    def run(*args, input=b""):
        return subprocess.run([binary, "--pack", pack, *map(str, args)], input=input,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)

    def rejected(*args, input=b"", mentions=None):
        result = run(*args, input=input)
        assert result.returncode != 0, (args, result.stdout, result.stderr)
        assert result.stdout == b"", (args, result.stdout)
        if mentions is not None:
            assert mentions in result.stderr, (args, result.stderr)

    help_result = subprocess.run([binary, "--help"], capture_output=True, check=False)
    assert help_result.returncode == 0 and b"--tokenize" in help_result.stdout
    rejected("--tokenize", "--unknown")
    rejected("--tokenize", "--prefill-mode", "verifier")
    rejected("--tokenize", "--study-file", "study", "--study-id", "a" * 64)
    rejected("--prefill-mode", "invalid")
    rejected("--tokenize", "--context", "0", "--prompt", "x")
    rejected("--tokenize", "--workers", "-1", "--prompt", "x")
    rejected("--tokenize", "--expert-slots", "10241", "--prompt", "x")
    rejected("--tokenize", "--expert-slots", "auto", "--prompt", "x")
    for value in ("Auto", "-1", "10241", "auto1", ""):
        rejected("--tokenize", "--expert-slots", value, "--prompt", "x")
    rejected("--tokenize", "--max-tokens", "1x", "--prompt", "x")
    rejected("--tokenize", "--prompt", "a", "--prompt-file", "missing")
    empty_chat = run("--tokenize", "--prompt", "")
    assert empty_chat.returncode == 0, empty_chat.stderr
    assert json.loads(empty_chat.stdout)["ids"]
    rejected("--tokenize", "--context", "1", "--prompt", "hello")
    result = run("--tokenize", "--raw", "--prompt", "hello world")
    assert result.returncode == 0, result.stderr
    tokenized = json.loads(result.stdout)
    assert tokenized["text"] == "hello world" and tokenized["ids"]
    result = run("--tokenize", "--raw", input=b"hello world")
    assert result.returncode == 0 and json.loads(result.stdout) == tokenized
    result = run("--tokenize", "--raw", input=b"")
    assert result.returncode == 0 and json.loads(result.stdout) == {"ids": [], "text": ""}
    result = run("--tokenize", "--raw", input=b"a\x00b")
    assert result.returncode == 0 and json.loads(result.stdout)["text"] == "a\x00b"

    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        native, ple, batch = root / "native", root / "ple", root / "requests.json"
        native.touch()
        ple.touch()
        model = ("--native", native, "--ple-gguf", ple)
        for content in ('{}', '[]', '[{"prompt":"x","max_tokens":0}]',
                        '[{"prompt":"x","max_tokens":true}]',
                        '[{"prompt":"","max_tokens":1}]',
                        '[{"prompt":"x","max_tokens":1,"extra":2}]',
                        '[{"prompt":"x","max_tokens":1}] trailing'):
            batch.write_text(content, encoding="utf-8")
            rejected(*model, "--requests-file", batch)
        batch.write_text(json.dumps([{"prompt": "", "max_tokens": 1}]), encoding="utf-8")
        result = run("--tokenize", "--requests-file", batch)
        assert result.returncode == 0 and json.loads(result.stdout) == json.loads(empty_chat.stdout)
        rejected(*model, "--requests-file", batch, "--guarded")
        batch.write_text(json.dumps([{"prompt": "", "max_tokens": 1},
                                     {"prompt": "hello", "max_tokens": 1}]), encoding="utf-8")
        result = run("--tokenize", "--requests-file", batch)
        assert result.returncode == 0 and len(result.stdout.splitlines()) == 2
        batch.write_text(json.dumps([{"prompt": "", "max_tokens": 1},
                                     {"prompt": "hello " * 100, "max_tokens": 1}]), encoding="utf-8")
        rejected("--tokenize", "--requests-file", batch, "--context",
                 str(len(json.loads(empty_chat.stdout)["ids"]) + 1))
        batch.write_text(json.dumps([{"prompt": "hello", "max_tokens": 1}]), encoding="utf-8")
        rejected(*model, "--requests-file", batch, "--raw")
        rejected(*model, "--requests-file", batch, "--max-tokens", "1")
        rejected(*model, "--requests-file", batch, "--context", "1", "--guarded")

        trace = root / "boundary.jsonl"
        binding = "0123456789abcdef" * 4
        capture = ("--boundary-file", trace, "--boundary-id", binding)
        guarded = (*model, "--requests-file", batch, "--guarded")
        rejected(*model, "--requests-file", batch, *capture, mentions=b"--guarded")
        rejected(*model, "--prompt", "hello", "--guarded", *capture)
        rejected("--tokenize", "--requests-file", batch, *capture)
        rejected("--tokenize", "--requests-file", batch, "--guarded", *capture)
        rejected(*guarded, "--boundary-file", trace)
        rejected(*guarded, "--boundary-id", binding)
        rejected(*guarded, *capture, "--boundary-id", binding)
        rejected(*guarded, *capture, "--boundary-file", trace)
        rejected(*guarded, *capture, "--context", "1")
        dangling = root / "dangling"
        dangling.symlink_to(trace)
        for path in ("", native, dangling, root / "missing" / "trace"):
            rejected(*guarded, "--boundary-file", path, "--boundary-id", binding)
        real = root / "real"
        (real / "a" / "b").mkdir(parents=True)
        alias = root / "alias"
        alias.symlink_to(real, target_is_directory=True)
        for parent in (alias, alias / "a" / "b"):
            path = parent / "trace"
            rejected(*guarded, "--boundary-file", path, "--boundary-id", binding)
            assert not path.exists()
        for invalid in ("", binding[:-1], binding + "0", binding.upper(), "g" + binding[1:]):
            rejected(*guarded, "--boundary-file", trace, "--boundary-id", invalid)
        assert not trace.exists()
        for options in ((), capture):
            for grant in (b"", b"X"):
                result = run(*guarded, *options, input=grant)
                assert result.returncode != 0 and result.stdout == b"R", (result.stdout, result.stderr)
                assert not trace.exists()


if __name__ == "__main__":
    main()
