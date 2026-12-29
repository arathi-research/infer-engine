"""Read only the registered project and matched returns and the earlier arena stop."""
import deep256_campaign_exposure as exposure
import deep256_campaign_guard as guard
import deep256_campaign_matched as bracket
import deep256_campaign_project as coding
import deep256_dual_inputs as prior
from deep256_isolation import handoff
from deep256_panel import _json, need
import deep256_reclaim_review as review

_PINS = {
    167: (coding,
          'fd67fbe484942755c52f62a48caccf735cab0bb09df366c90941bd30516e1ce3',
          '10476cfa35e5714b6e70c4f52fe8e1cbab199218f996d2ac0f7bdc0662e5efd6',
          '4e72f46758af98ac18f9555c03b326eb7d3848b053874fc332cc5418892347f6',
          '257f659e26288e1f507f2d505e2cf3b9090273d52bd7f433f277bbe4581d8d77'),
    168: (bracket,
          'b80a0cb4320c8a3f538ded259d7642c7ca13d0118eeb9f312c807c73934801ad',
          'dd2678e18def729c131b0eff28a38bb940afa6bff77707841ac71602efc3aac6',
          '81714efcd7200f5468c4cbda64252f9ded31e3f1adbc941f3a6790414c78e3ff',
          'f6137f0a9f3244a45b52324924c8d3340d5d9392e28d6b602390647f878b157d'),
}
_LOGS = {
    'A1': '91e7f531bb1f550b827360b22799a23acb351a8ff6f7c42fcfb377dcb311aead',
    'B1': '60ed3958fdc011c5b6c777b5e11683eba6248ae10769c4f867dfad40362c4467',
    'B2': 'b3cc668a1a7adc7cd757e56517d20d6ec7b39e8ade88ab5c429d6a8e180f6981',
    'A2': '8d18d01e6614ac1f107b8173041e683b16a79855f10e20ee628fcbd48f1c34de',
}


def reopen(source, issue, *, workers=False):
    study, plan, journal, sha, _ = _PINS[issue]
    result, arms, audits, receipt, proof = review.read(source, study, plan_sha256=plan,
                                                      journal_sha256=journal, workers=workers)
    need(proof == sha and receipt['issue'] == issue, 'different bracket evidence')
    return result, arms, audits, receipt, proof


def boundaries(source, issue, order):
    study, _, _, _, sha = _PINS[issue]
    need(tuple(order) == study.ORDER, 'different boundary order')
    evidence = handoff._Evidence(source)
    fences = evidence.read('phase-fences.jsonl', 0o600)
    owners = [evidence.read('comparison/'+arm+'/owner.json') for arm in order]
    samples = evidence.read('reclaim.jsonl', 0o600)
    need(guard.digest(evidence.files) == sha and samples.endswith(b'\n'), 'different phase data')
    return fences, owners, [_json(r) for r in samples.splitlines()]


def project(source):
    result, arms, _, plan, evidence = reopen(source, 167)
    groups, _ = coding.score.read(arms, plan['spec']['bindings'], plan['cases'])
    return groups, result['timing'], evidence


def matched(source):
    result, arms, audits, _, evidence = reopen(source, 168)
    for key in bracket.ORDER:
        audits[key]['suffix_by_request'] = audits[key]['native']['suffix_by_request']
    return arms, audits, result['timing'], evidence


def _exposure(text, expected):
    suffix = [s[2] if s else 0 for _, s in exposure._summaries(text)]
    need(len(suffix) == 24 and sum(suffix) == expected['suffix_offered'] and
         sum(suffix[1:-1]) == expected['writer_suffix_offered'], 'incomplete per-writer exposure')
    return suffix


def original(source):
    arms, audits, timing, proof = prior.arena(source)
    evidence = handoff._Evidence(source)
    for key, sha in _LOGS.items():
        path = 'comparison/'+key+'/engine.log'
        raw = evidence.read(path, 0o600)
        need(evidence.files[path] == sha, 'different native log')
        audit = audits[key]
        audit['suffix_by_request'] = _exposure(raw.decode(), audit['native'])
    return arms, audits, timing, proof
