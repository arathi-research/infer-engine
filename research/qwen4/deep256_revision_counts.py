"""Post-measurement counts for a completed revision bracket rejected for timing."""
from deep256_panel import need
import deep256_revision_budget as budget
import deep256_revision_panel as panel
import deep256_revision_score as score


def _counts(tasks, policy):
    first = budget.POLICIES[policy][0]
    writers = [task[first] for task in tasks.values()]
    retries = [task[policy] for task in tasks.values() if not task[first]['primary']]
    calls = writers + retries
    # A retried first attempt cannot pass primary or be verified. Only the
    # terminal attempt can therefore contribute to either final count.
    solved = {row['name'] for row in calls if row['verified']}
    counts = dict(calls=len(calls), prompt=sum(r['n'] for r in calls), output=sum(r['out'] for r in calls),
                  first_verified=sum(r['verified'] for r in writers), retries=len(retries),
                  retry_verified=sum(r['verified'] for r in retries), final_primary=sum(r['primary'] for r in calls),
                  final_verified=len(solved))
    return counts, solved


def _changes(before, after):
    return dict(lost=len(before - after), gained=len(after - before))


def _domain(groups, domain):
    arms, solved = {}, {}
    for label in panel.ORDER:
        arms[label], solved[label] = {}, {}
        for policy in budget.POLICIES:
            arms[label][policy], solved[label][policy] = _counts(groups[label][domain], policy)
    for label, arm in arms.items():
        for policy, counts in arm.items():
            if policy != 'eager_retry':
                counts['against'] = {ref: _changes(solved[ref]['eager_retry'], solved[label][policy])
                                     for ref in panel.ORDER}
    left, right = panel.ORDER
    drift = {policy: _changes(solved[left][policy], solved[right][policy]) for policy in budget.POLICIES}
    return dict(arms=arms, drift=drift)


def diagnostics(arms, bindings, cases):
    """Authenticate both starts together. Elapsed time is an input check only."""
    need(isinstance(arms, dict) and arms.keys() == set(panel.ORDER), 'missing or unexpected revision start')
    roster, links = score.validate_bindings(bindings, cases)
    groups, wall = {}, 0
    for label in panel.ORDER:
        saved = arms[label]
        need(isinstance(saved, dict) and saved.get('label') == label, 'revision start order drift')
        groups[label], physical = score._read(saved, bindings, cases, roster, links)
        wall += physical['wall_s']
    need(wall <= score._BRACKET_S, 'revision bracket exceeds work budget')
    return dict(domains={domain: _domain(groups, domain) for domain in bindings})
