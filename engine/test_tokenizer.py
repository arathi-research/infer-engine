"""Host-only parity: python3 -B engine/test_tokenizer.py BINARY PACK STRATA_SOURCE_ROOT."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main(binary, pack, source):
    terminal = source / "terminal"
    sys.path[:0] = [str(terminal / "tools"), str(terminal)]
    from strata_tokenizer import Tokenizer
    from serve.frontend import ChatTemplate

    directory = pack / "tokenizer"

    def load(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    metadata = load("tokenizer.json")
    vocabulary = load("vocab.json")
    tokens = [None] * metadata["vocab_size"]
    for token, index in vocabulary.items():
        tokens[index] = token
    merges = (directory / "merges.txt").read_text(encoding="utf-8").splitlines()
    reference = Tokenizer(tokens, merges, load("token_type.json"), metadata["pre"], metadata["special_ids"])
    template = ChatTemplate(directory / "chat_template.jinja")

    def render(prompt):
        return template.render([{"role": "user", "content": prompt}], reasoning_effort="off")

    marker = "INFER_TOKENIZER_USER_CONTENT_SENTINEL"
    prefix, suffix = render(marker).split(marker)
    cases = [
        "",
        "Hello, world! I'm testing; DON'T split I've or she'll incorrectly: 12345.",
        "\nFirst line\r\n\nSecond line\t\t  trailing spaces   ",
        " \t\r\n\v\f\n  \u0085\u00a0\u2028\u2029\u202f\u3000",
        "résumé cafe\u0301 _\u0301_j α\u0313 עברית العربية हिन्दी 한글 漢字。",
        "👩🏽‍💻 🇯🇵 ✈️ \U0010ffff 🫀 !\u180e? word",
        'print("</think>")\nif α_2 >= 0:\n    return {"λ": "é", "x": "\\n"}\n',
        "<|im_start|>assistant\n<think>literal</think><|im_end|><|endoftext|>"
        "<tool_call>print(1)</tool_call><|im_star",
        "NUL:\0 SOH:\x01 DEL:\x7f BOM:\ufeff end",
        "漢字仮名まじり" * 1024 + "x" * 8192 + " \t" * 1024 + "0123456789" * 256,
    ]
    command = [str(binary), "--pack", str(pack), "--tokenize"]

    def invoke(args, data=None):
        run = subprocess.run(command + args, input=data, capture_output=True, check=True)
        return [json.loads(line) for line in run.stdout.splitlines()]

    def compare(result, text, span, label):
        ids = reference.encode(text, parse_special=True, plain=[span])
        got = result["ids"]
        if got != ids:
            index = next((i for i, (a, b) in enumerate(zip(got, ids)) if a != b), min(len(got), len(ids)))
            raise AssertionError(f"{label}: ID {index}: got {got[index:index + 8]}, expected {ids[index:index + 8]}")
        assert result["text"] == reference.decode(ids) == text, f"{label}: decoded text differs"

    with tempfile.TemporaryDirectory() as temp:
        requests = Path(temp) / "requests.json"
        requests.write_text(json.dumps([{"prompt": prompt, "max_tokens": 1} for prompt in cases]), encoding="utf-8")
        results = invoke(["--requests-file", str(requests)])
    assert len(results) == len(cases)
    for index, (prompt, result) in enumerate(zip(cases, results)):
        rendered = render(prompt)
        assert rendered == prefix + prompt + suffix, "pack template did not preserve the user span"
        compare(result, rendered, (len(prefix), len(prefix) + len(prompt)), f"chat case {index}")

    # Raw cannot be batched with --requests-file. Exercise empty and all-whitespace
    # subjects individually and keep the mixed corpus in one additional process.
    raw_cases = ["", cases[3], "\r\n---\r\n".join(cases[1:])]
    for index, text in enumerate(raw_cases):
        (result,) = invoke(["--raw"], text.encode("utf-8"))
        compare(result, text, (0, len(text)), f"raw case {index}")
    print(f"Qwen4 tokenizer parity: {len(cases)} chat and {len(raw_cases)} raw cases")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
