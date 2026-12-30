#!/usr/bin/env python3
import json
import os
import pathlib
import subprocess
import sys
import tempfile


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_cli.py BINARY PACK")
    binary, pack = sys.argv[1:]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env["CUDA_VISIBLE_DEVICES"] = ""

    def run(*args, input=b""):
        return subprocess.run([binary, "--pack", pack, *map(str, args)], input=input,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                              timeout=30, env=env)

    def rejected(*args, input=b"", mentions=None):
        result = run(*args, input=input)
        assert result.returncode != 0, (args, result.stdout, result.stderr)
        assert result.stdout == b"", (args, result.stdout)
        if mentions is not None:
            assert mentions in result.stderr, (args, result.stderr)

    help_result = subprocess.run([binary, "--help"], capture_output=True, check=False)
    assert help_result.returncode == 0 and b"--tokenize" in help_result.stdout
    assert b"--session-first" in help_result.stdout and b"--session-probe" in help_result.stdout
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

        cache = ("--session-cache-mib", "512")
        rejected(*model, *cache, mentions=b"requires --requests-file")
        rejected(*guarded, *cache, mentions=b"invalid session requests JSON")
        for value in ("0", "4097", "-1", "+1", "1x", "", "4294967297"):
            rejected(*guarded, "--session-cache-mib", value, mentions=b"invalid --session-cache-mib")
        rejected(*guarded, "--session-cache-mib", mentions=b"missing value")
        rejected(*guarded, *cache, *cache, mentions=b"duplicate option")
        for flags in (("--prefill-mode", "batched"), ("--expert-slots", "auto"),
                      ("--expert-slots", "4095"), ("--workers", "12"), ("--raw",),
                      ("--max-tokens", "1"), ("--prompt", "hello"), capture,
                      ("--study-file", root / "study", "--study-id", binding)):
            rejected(*guarded, *cache, *flags)
        rejected("--tokenize", "--requests-file", batch, *cache, mentions=b"--session-cache-mib")
        for value in ("off", "Host", "DEVICE", "auto", "device ", ""):
            rejected(*guarded, *cache, "--session-gdn", value, mentions=b"invalid --session-gdn")
        rejected(*guarded, *cache, "--session-gdn", mentions=b"missing value")
        rejected(*guarded, *cache, "--session-gdn", "host", "--session-gdn", "device",
                 mentions=b"duplicate option")
        for mode in ("host", "device"):
            gdn = ("--session-gdn", mode)
            # Ordinary guarded requests must not silently ignore the selector.
            rejected(*guarded, *gdn, mentions=b"--session-gdn requires")
            rejected(*guarded, "--session-cache-mib", "511", *gdn, mentions=b"--session-gdn requires")
            rejected(*guarded, *cache, *gdn, "--context", "262143", mentions=b"--session-gdn requires")
            rejected("--tokenize", "--requests-file", batch, *cache, *gdn)
            for flags in (("--prefill-mode", "batched"), ("--expert-slots", "auto"),
                          ("--expert-slots", "4095"), ("--workers", "12"), capture,
                          ("--study-file", root / "study", "--study-id", binding)):
                rejected(*guarded, *cache, *gdn, *flags, mentions=b"--session-cache-mib requires")
        assert not trace.exists()

        prompt = "hello world"
        chat = run("--tokenize", "--prompt", prompt)
        assert chat.returncode == 0, chat.stderr
        chat_len = len(json.loads(chat.stdout)["ids"])
        raw_len = len(tokenized["ids"])
        split = dict(op="split", owner="owner", workspace="work", revision="r1",
                     share="snapshot", branch="private", prompt=prompt, generation=1,
                     cut=chat_len - 1, max_tokens=1)
        reset = dict(split, op="reset", cut=0)
        append = dict(reset, op="append")
        replay = dict(reset, op="replay")

        def write_rows(*rows):
            batch.write_text(json.dumps(rows), encoding="utf-8")

        for rows in ((), (append,), (split, replay), (reset, dict(append, branch="other")),
                     (reset, dict(replay, generation=2)), (split, dict(split, owner="")),
                     (split, dict(split, prompt="")), (split, dict(split, max_tokens=0)),
                     (split, dict(split, generation=True)), (split, dict(split, cut=0)),
                     (split, dict(reset, cut=1)), (split, dict(split, extra=1)),
                     (split, {k: v for k, v in split.items() if k != "share"}), (split,) * 33):
            write_rows(*rows)
            rejected(*guarded, *cache, mentions=b"invalid session requests JSON")
        write_rows(dict(split, max_tokens=8192), split)
        rejected(*guarded, *cache, "--context", str(chat_len + 1),
                 mentions=b"invalid session requests JSON")  # Caps sum before context clipping.
        for content in (
            json.dumps([split]).replace('"cut":', '"\\u0063ut": 1, "cut":').encode(),
            json.dumps([split]).encode() + b" trailing",
            json.dumps([split]).encode().replace(b"hello world", b"\xff"),
        ):
            batch.write_bytes(content)
            rejected(*guarded, *cache, mentions=b"invalid session requests JSON")

        for cut in (chat_len, chat_len + 1):
            write_rows(split, dict(split, cut=cut))
            rejected(*guarded, *cache, mentions=b"nonempty suffix")
        write_rows(reset, replay)
        rejected(*guarded, *cache, "--context", str(chat_len + raw_len),
                 mentions=b"session prompt does not fit context")

        with batch.open("wb") as stream:
            stream.truncate(8 * 1024 * 1024 + 1)
        rejected(*guarded, *cache, mentions=b"exceeds 8 MiB")
        fifo = root / "pipe"
        os.mkfifo(fifo)
        rejected(*model, "--requests-file", fifo, "--guarded", *cache, mentions=b"regular file")

        write_rows(split, reset, replay, append)
        rejected(*guarded, mentions=b"invalid request object")  # Typed JSON is opt-in.
        for value, deny in (("1", b""), ("4096", b"X")):
            result = run(*guarded, "--session-cache-mib", value, "--json",
                         "--context", str(chat_len + 2 * (raw_len + 1) + 1), input=deny)
            assert result.returncode == 1 and result.stdout == b"R", (result.stdout, result.stderr)
            assert b"guard grant" in result.stderr, result.stderr

        write_rows(dict(split, op="save"), dict(split, op="reuse"), reset)
        for mode in ("host", "device"):
            gdn = ("--session-gdn", mode)
            rejected(*guarded[:-1], *cache, *gdn, mentions=b"--session-gdn requires")
            rejected(*guarded, *cache, *gdn, "--expert-slots", "8192",
                     mentions=b"--session-cache-mib requires 4096 expert slots")
            for deny in (b"", b"X"):
                result = run(*guarded, *cache, *gdn, input=deny)
                assert result.returncode == 1 and result.stdout == b"R", (result.stdout, result.stderr)
                assert b"guard grant" in result.stderr, result.stderr

        def first_args(*, slots="4096", workers="13", context="262144", mib="512", mode="host"):
            return (*model, "--context", context, "--workers", workers, "--expert-slots", slots,
                    "--requests-file", batch, "--guarded", "--session-cache-mib", mib,
                    "--session-gdn", mode, "--session-first")

        for slots in ("4096", "8192"):
            for deny in (b"", b"X"):
                result = run(*first_args(slots=slots), input=deny)
                assert result.returncode == 1 and result.stdout == b"R", (result.stdout, result.stderr)
                assert b"guard grant" in result.stderr, result.stderr

        rejected("--tokenize", "--prompt", prompt, "--session-first", mentions=b"--session-first requires")
        for options in (dict(slots="auto"), dict(slots="8191"), dict(workers="12"),
                        dict(context="262143"), dict(mib="511"), dict(mode="device")):
            rejected(*first_args(**options), mentions=b"--session-first requires")
        first = first_args()
        for key in ("--context", "--workers", "--expert-slots", "--session-cache-mib", "--session-gdn",
                    "--guarded"):
            i = first.index(key)
            rejected(*first[:i], *first[i + (1 if key == "--guarded" else 2):],
                     mentions=b"--session-first requires")
        for flags in (("--prefill-mode", "verifier"), ("--prefill-mode", "batched"), ("--json",),
                      capture, ("--study-file", root / "study", "--study-id", binding)):
            rejected(*first, *flags, mentions=b"--session-first requires")
        rejected(*first, "--session-first", mentions=b"duplicate option")
        rejected(*first, "true", mentions=b"unknown option: true")

        for row in (split, dict(split, op="restore"), append, replay):
            write_rows(reset, row)
            rejected(*first, mentions=b"--session-first accepts only save, reuse and reset")

        probe = (*first, "--session-probe")
        save, reuse = dict(split, op="save", max_tokens=2), dict(split, op="reuse", max_tokens=64)
        write_rows(save, reuse)
        rejected(*first[:-1], "--session-probe", mentions=b"--session-probe requires --session-first")
        i = probe.index("--guarded")
        rejected(*probe[:i], *probe[i + 1:], mentions=b"--session-first requires")
        rejected(*probe, "--json", mentions=b"--session-first requires")
        rejected(*probe, "--session-probe", mentions=b"duplicate option")
        for options in (dict(slots="auto"), dict(slots="8191"), dict(workers="12"),
                        dict(context="262143"), dict(mib="511"), dict(mode="device")):
            rejected(*first_args(**options), "--session-probe", mentions=b"--session-first requires")

        for op, cut in (("reset", 0), ("append", 0), ("split", save["cut"]), ("restore", save["cut"])):
            write_rows(save, dict(save, op=op, cut=cut))
            rejected(*probe, mentions=b"--session-probe accepts only save and reuse")
        for cap in (1, 65):
            write_rows(save, dict(reuse, max_tokens=cap))
            rejected(*probe, mentions=b"--session-probe requires max_tokens between 2 and 64")
        write_rows(save, dict(reuse, prompt="hello world " * 2049))
        rejected(*probe, mentions=b"--session-probe prompt exceeds 2048 tokens")
        write_rows(save, *([reuse] * 8))
        rejected(*probe, mentions=b"--session-probe batch exceeds 8 requests")

        # Valid boundary caps and eight requests get to R, but never touch CUDA.
        write_rows(save, *([reuse] * 7))
        for slots in ("4096", "8192"):
            result = run(*first_args(slots=slots), "--session-probe", input=b"X")
            assert result.returncode == 1 and result.stdout == b"R", (result.stdout, result.stderr)
            assert b"guard grant" in result.stderr, result.stderr
        assert not trace.exists()


if __name__ == "__main__":
    main()
