"""Fixed-record short-first retry insurance; no timing or serving inference."""
import deep256_campaign as campaign
import deep256_lazy_inputs as inputs
import deep256_lazy_policy as policy
import deep256_lazy_score as scoring
import deep256_lazy_sources as sources
from deep256_panel import need

_ARMS = ('A1', 'A2')
_GROUPS = {'repairs': slice(0, 16), 'transfer': slice(16, 22)}


def _compare(bundle):
    # This also validates roster order, verdict bindings, and the original #97 projection.
    old = scoring.score(bundle)['repositories']
    result, old_losses, insured_losses = {}, set(), set()
    for group, span in _GROUPS.items():
        eager_sets = {}
        for f in _ARMS:
            rows = bundle['full'][f][group]['rows']
            eager_sets[f] = {row['name'] for row, case in zip(rows, bundle['direct']['A1']['cases'][span], strict=True)
                             if policy.project(row, case, bundle['full'][f]['holdouts'].get(row['name']))['baseline_ok']}
        required = set.union(*eager_sets.values())
        pairs = {}
        for f in _ARMS:
            full = bundle['full'][f]
            for d in _ARMS:
                rows, cases = full[group]['rows'], bundle['direct'][d]['cases'][span]
                baseline, previous, insured = set(), set(), set()
                calls = tokens = eager_calls = eager_tokens = old_calls = old_tokens = rescues = 0
                for row, case in zip(rows, cases, strict=True):
                    name = row['name']
                    work = policy.project(row, case, full['holdouts'].get(name))
                    if work['baseline_ok']:
                        baseline.add(name)
                    if work['routed_ok']:
                        previous.add(name)
                    eager_calls += len(row['calls'])
                    eager_tokens += work['baseline_tokens']
                    old_calls += 1 + int(work['fallback'])
                    old_tokens += work['routed_tokens']
                    calls += 1
                    # The counterfactual requests are uncached, including the retry payload.
                    tokens += case['n']
                    solved = case['verified']
                    if work['fallback']:
                        calls += len(row['calls'])
                        tokens += sum(call['n'] for call in row['calls'])
                        solved = work['baseline_ok']
                        rescues += int(solved)
                    if solved:
                        insured.add(name)
                label = f'direct_{d}_full_{f}'
                prior = old[group]['pairs'][label]
                need(old_tokens == prior['tokens'] and len(previous) == prior['solved']
                     and len(required - previous) == prior['losses']
                     and eager_tokens == old[group]['stock'][f]['tokens'], 'historical projection drift')
                old_losses.update(required - previous)
                insured_losses.update(required - insured)
                budget = 3 * eager_tokens // 4 - tokens
                gates = dict(no_loss=required <= insured, tokens=4 * tokens <= 3 * eager_tokens,
                             calls=calls <= eager_calls + len(rows))
                pairs[label] = dict(tasks=len(rows), eager=dict(solved=len(baseline), calls=eager_calls,
                                    input_tokens=eager_tokens),
                                    previous=dict(solved=len(previous), calls=old_calls, input_tokens=old_tokens,
                                                  losses=len(required - previous)),
                                    insured=dict(solved=len(insured), calls=calls, input_tokens=tokens,
                                                 rescues=rescues, losses=len(baseline - insured),
                                                 union_losses=len(required - insured)),
                                    token_budget=budget, gates=gates, screen=all(gates.values()))
        result[group] = pairs
    return result, old_losses, insured_losses


def regression(bundle):
    """Return the uniquely bound previously lost repair for independent regression."""
    _, lost, _ = _compare(bundle)
    roster = [task.name for task in campaign.tasks()]
    need(len(roster) == len(set(roster)) == 22 and len(lost) == 1, 'regression identity not unique')
    name = next(iter(lost))
    need(name in roster[:16] and [case['name'] for case in bundle['direct_plan']['cases'][1:-2]] == roster,
         'regression identity not bound to repair roster')
    return name


def study(source):
    full_root, direct_root = source
    bundle = sources.load(full_root, direct_root)
    bindings = inputs.render(bundle)
    pairs, old_losses, insured_losses = _compare(bundle)
    return dict(sources=bundle['hashes'], inputs=bindings, pairs=pairs,
                distinct_previous_losses=len(old_losses), distinct_insured_losses=len(insured_losses),
                screen=all(pair['screen'] for group in pairs.values() for pair in group.values()),
                deployment=False)
