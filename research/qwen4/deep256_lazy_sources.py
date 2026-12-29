"""Authenticate the two stock brackets before interpreting any repair observations."""
from hashlib import sha256
import json
from pathlib import Path
import re

import deep256_campaign as campaign
import deep256_cta_panel as cta
from deep256_panel import Invalid, _json, digest, need
import deep256_prefix_audit as audit
import deep256_prefix_repairs as workload
import deep256_productivity as prod
import deep256_repairs as repairs


_SHA256 = {
    'prefix_plan': '490ff33521d96cf2258bedc728312dfd75352e412446027955944a210d1c752c',
    'full_A1': 'a2b2b71bb70e409b78d96ef544a9c026fd382efc1a3f5fff02f4953da80063c9',
    'full_A2': 'c96599ef1c00489e5f3dc1b9eaf61eda545ede865e74103c41f8a2ca46a68078',
    'engine_A1': '95b590dea97d8332e58869345e3c1066486ef211ab416f38715c29b05d96077a',
    'engine_A2': 'd710cc494a3066b7fbb369888783a2b5d68d9bd8e9d0f9d50da5f19177730f0f',
    'direct_plan': '9a541251aa9dfd366a98bb31933dcfc9934542d6e3ab2ac7bb8fd6fd06d4294d',
    'direct_A1': '05032f585458684d53a9dccd47442ae6481c4a270f02fb410f45b1537bae5354',
    'direct_A2': '0daedc5b3729f42fbe224c506b9b25f5e4354c4c455b08bfdd645d3dfd046711',
}


def _read(path, label):
    try:
        with path.open('rb') as stream:
            raw = stream.read(1 << 20)
    except OSError:
        raise Invalid('missing frozen source') from None
    need(sha256(raw).hexdigest() == _SHA256[label], 'frozen source drift')
    return raw


def _native(raw, argv):
    launches = [line.split(b' --serve ', 1)[1].split() for line in raw.splitlines() if b' --serve ' in line]
    need(launches == [[arg.encode() for arg in argv[2:]]] and
         re.findall(rb'strata serve: prompt chunk (\w+): (\d+) tokens\b', raw) == [(b'auto', b'32768')],
         'unmatched stock prefill configuration')


def _plans(prefix, direct):
    spec, cfg = direct['spec'], prefix['cfg']
    need(prefix['epoch'] == 'epoch43' and prefix['order'] == ['A1', 'B', 'A2'] and prefix['tail_chars'] == 512
         and direct['issue'] == 89 and direct['track'] == 'cta-engine' and spec['order'] == list(cta.ORDER)
         and spec['retries'] == 0 and spec['profile'] == direct['profile'] == 'SOLO'
         and prefix['seed'] == direct['seed'] == 173 and prefix['binary'] == direct['binary']
         and prefix['release'] == direct['release'] and cfg == direct['cfg'], 'unmatched stock plans')
    # Profile.argv checks the solo recipe. Close the switch set too: no pin, cut or chunk overrides.
    args = cfg['args']
    need(not cfg['extra_env'] and [arg for arg in args if arg.startswith('--')] == (
        '--pack --native --ple-gguf --ple-io --expert-profile --resident-experts --kv --expert-cache '
        '--pool-affinity --host-core --vram-reserve-mib --ram-keep-gib --max-context --pool-workers '
        '--prefill --mtp --spec --spec-min-p').split() and args[args.index('--prefill')+1] == 'auto'
        and campaign.Profile.SOLO.argv(cfg) == direct['stock_argv'], 'non-stock command')


def _controls(prefix, direct):
    old, new = prefix['repairs'], direct['controls']
    specs = repairs._specs(True)
    need(old['schema'] == 1 and new == dict(old, tasks=new['tasks']) and
         all(cta._sha(old[k]) for k in ('checks_sha256', 'grader_sha256', 'sandbox_sha256')) and
         len(old['tasks']) == len(new['tasks']) == len(specs) == 16, 'unmatched primary checks')
    originals = repairs._fixtures(True)
    changed = 0
    for a, b, spec in zip(old['tasks'], new['tasks'], specs, strict=True):
        # The enclosing file may have changed; the extracted subject and check must not.
        f = originals[spec.name]
        need(cta._sha(a['source_sha256']) and cta._sha(b['source_sha256']) and
             a == dict(b, source_sha256=a['source_sha256']) and
             a == dict(name=spec.name, source=spec.path, function=spec.function, source_sha256=a['source_sha256'],
                       prompt_sha256=repairs._sha(f.task.prompt.encode()), gold_sha256=repairs._sha(f.gold.encode()),
                       broken_sha256=repairs._sha(f.broken.encode()), cases=len(spec.cases),
                       inputs_sha256=repairs._sha(f.cases), outputs_sha256=f.outputs_sha256,
                       gold_ok=True, broken_ok=False), 'unmatched repair subject or check')
        changed += a['source_sha256'] != b['source_sha256']
    need(changed == 5, 'unexpected source-container drift')
    independent = {name: dict(prompt=digest(f.task.prompt), cases=len(json.loads(f.cases)['inputs']),
                              inputs=repairs._sha(f.cases), outputs=f.outputs_sha256)
                   for group in audit.suites() for name, f in group.items()}
    need(prefix['controls'] == direct['independent'] == independent, 'unmatched independent checks')


def _row(row, hidden):
    calls, checks = row['calls'], row['checks']
    need(row['mode'] == 'direct' and len(calls) == len(checks) in (1, 2) and
         checks[0]['ok'] is (len(calls) == 1) and (hidden is None or len(hidden) == len(calls)),
         'incomplete writer or retry grades')
    for i, (call, check) in enumerate(zip(calls, checks, strict=True)):
        n, out, cached = (call[k] for k in ('n', 'out', 'cached'))
        need(call['role'] == ('retry' if i else 'writer') and call['end'] == 'stop' and
             cta._sha(call['prompt']) and cta._sha(call['answer']) and call['cap'] == campaign.CAP == 768 and
             all(type(v) is int for v in (n, out, cached)) and 0 <= cached < n <= 262144-campaign.CAP and
             0 < out <= campaign.CAP, 'invalid historical request')
        need(type(check['ok']) is bool and isinstance(check['reason'], str) and
             check['ok'] == (check['reason'] == '') and cta._real(call['seconds'], positive=True) and
             cta._real(check['seconds'], positive=True), 'invalid historical check')
        if hidden is not None:
            need(hidden[i]['answer'] == call['answer'] and type(hidden[i]['ok']) is bool, 'unbound hidden grade')
    need(cta._real(row['seconds'], positive=True) and
         sum(c['seconds'] + v['seconds'] for c, v in zip(calls, checks)) <= row['seconds'],
         'inconsistent repair wall')


def _group(group, tasks, holdouts):
    rows, summary = group['rows'], group['summary']
    need([r['name'] for r in rows] == [t.name for t in tasks] and group['signature'] == workload._signature(rows),
         'wrong historical roster or primary grade signature')
    for row in rows:
        _row(row, holdouts.get(row['name']))
    expected = prod.summary(rows)
    elapsed = summary['seconds']
    need(cta._real(elapsed, positive=True) and expected['seconds'] <= elapsed, 'invalid historical panel wall')
    expected.update(seconds=elapsed, verified_per_hour=3600*expected['solved']/elapsed)
    need(summary == expected, 'unreconciled historical summary')


def load(full_root: Path, direct_root: Path) -> dict:
    prefix = _json(_read(full_root/'plan.json', 'prefix_plan'))
    direct_plan = _json(_read(direct_root/'plan.json', 'direct_plan'))
    _plans(prefix, direct_plan)
    _controls(prefix, direct_plan)
    roster = campaign.tasks()
    manifest, long_manifest = direct_plan['cases'], direct_plan['spec']['long_manifest']
    cta._manifests(manifest, long_manifest, roster)
    full, direct = {}, {}
    for arm in ('A1', 'A2'):
        root = full_root/'comparison'/arm
        _native(_read(root/'engine.log', 'engine_'+arm), direct_plan['stock_argv'])
        result = _json(_read(root/'result.json', 'full_'+arm))
        hidden = result['holdouts']
        need(result['safety_ok'] is True and hidden.keys() == audit.suites()[0].keys() and
             all(isinstance(v, list) for v in hidden.values()), 'unsafe or incomplete historical arm')
        _group(result['repairs'], roster[:16], hidden)
        _group(result['transfer'], roster[16:], {})
        panel = _json(_read(direct_root/'comparison'/arm/'panel.json', 'direct_'+arm))
        cta._validate(panel, manifest, long_manifest, roster)
        full[arm], direct[arm] = result, panel
    return dict(prefix_plan=prefix, direct_plan=direct_plan, full=full, direct=direct, hashes=_SHA256.copy())
