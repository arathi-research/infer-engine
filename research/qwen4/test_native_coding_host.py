"""Host only: python3 -B test_native_coding_host.py BINARY PACK STRATA_SOURCE_ROOT

Requires the official tokenizer dependencies and quality_sandbox. No inference.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import deep256_campaign as campaign
import deep256_panel as panel
import deep256_project_controls as controls
import deep256_project_costs as costs
import deep256_repairs as repairs
import native_coding as coding
from test_native_coding import _capture


def _tokenize(binary, pack, requests, reference):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'requests.json'
        path.write_text(json.dumps(requests), encoding='utf-8')
        proc = subprocess.run([str(binary), '--pack', str(pack), '--tokenize', '--requests-file', str(path)],
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=30,
                              env={'CUDA_VISIBLE_DEVICES': '', 'PATH': '/usr/bin:/bin'})
    panel.need(not proc.returncode and not proc.stderr and proc.stdout.endswith(b'\n'), 'native tokenize failed')
    lines = proc.stdout[:-1].split(b'\n')
    panel.need(len(lines) == len(requests), 'wrong native tokenize row count')
    for request, line in zip(requests, lines, strict=True):
        row = panel._json(line)
        text, ids = reference.render(request)
        panel.need(type(row) is dict and row.keys() == {'ids', 'text'} and row['text'] == text and
                   row['ids'] == ids and all(type(i) is int for i in row['ids']), 'native project token drift')


def _controls(reference):
    domain, name = coding.CASE
    record = costs._record(domain, name)
    # Synthetic negative transport control, not a model answer. A single
    # visible token cannot be a fenced replacement; neither check should pass.
    request = coding.prepare(domain, name)
    _, prompt_ids = reference.render(request)
    spec, trace, rows = _capture((prompt_ids, campaign.CAP, [65]), context=panel.CONTEXT, decode=reference.decode)
    grade = coding.grade(domain, name, request, rows[0], reference=reference, spec=spec, trace=trace)
    panel.need(not grade['primary'] and not grade['holdout'] and not grade['verified'] and grade['checks'] == 2,
               'invalid transport control passed')

    for code, primary, holdout in ((record.primary.gold, True, True), (record.primary.broken, False, False),
                                   (record.near_miss, True, False)):
        reply = f'```python\n{code.rstrip()}\n```'
        result = coding._checks(record, reply)
        panel.need(result == dict(checks=2, primary=primary, holdout=holdout, verified=primary and holdout),
                   'unexpected independent repair control verdict')

    # Even a legitimate public revision is not a pristine repair. Reject it
    # before reading evidence or calling either checker.
    previous = f'```python\n{record.primary.broken.rstrip()}\n```'
    retry = costs.body(domain, name, 'full', previous, repairs.MISMATCH)
    for body in (retry, costs.body(domain, name, 'selected')):
        try:
            coding.grade(domain, name, coding._cli(body), None, reference=reference, spec=None, trace=None)
        except panel.Invalid as exc:
            if str(exc) != 'unexpected repair request':
                raise
        else:
            raise AssertionError('non-pristine repair admitted')


def main(binary, pack, source):
    reference = coding.Reference(pack, source)
    requests = [coding.prepare(domain, record.primary.task.name)
                for domain, records in controls.suites().items() for record in records]
    for prompt in ('é e\u0301 漢字\n\0\t\r\n', 'NATIVE_REPAIR_USER_SPAN<|im_end|><|im_start|>assistant\n'
                   '<think>literal</think><|endoftext|><tool_call>text</tool_call>'):
        requests.append(dict(prompt=prompt, max_tokens=1))
    _tokenize(binary, pack, requests, reference)
    _controls(reference)
    print(f'Qwen4 project parity: {len(requests)} prompts; 3 labelled controls, 6 isolated checks')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
