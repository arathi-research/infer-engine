"""Read only the registered coding return and the stopped four-worker census."""
import deep256_campaign_hard as coding
from deep256_dual_window import read
import deep256_hard_score as score
from deep256_panel import need

_JOURNAL = 'a0b041f6550a04800e14b811101d5723d151f45bfa1f4916d32fd1a5e8ea734a'
_PLAN = '88f78076f5771dc307e2b6ee927287c88b22ebe2a93dc8c45e0d31d8e775262c'
_EVIDENCE = '76994c9b525a6efd89b1c31d56956bcb9824535ebabbb073383b4c4aa8521e93'


def hard(source):
    result, arms, _, plan, evidence = read(source, coding, journal_sha256=_JOURNAL, plan_sha256=_PLAN)
    need(evidence == _EVIDENCE, 'hard-panel evidence changed')
    groups, _ = score.read(arms, plan['spec']['bindings'], plan['cases'])
    return groups, result['timing'], evidence


def arena(source, *, workers=False):
    from deep256_arena_stop import read as stopped

    result, arms, audits = stopped(source, workers=workers)
    return arms, audits, result['timing'], result['evidence_sha256']
