"""Leave the end of the declared public snapshot in each fresh prefill."""
import deep256_panel as p
import deep256_prefix as prefix
import deep256_prefix_gate as gate


TAIL_CHARS = 512


def reserve_tail(body):
    """Convert a workload's explicit whole-message pin, never infer a public boundary."""
    spec = body.get('strata_prefix')
    if spec is None:
        return body
    p.need(body.get('cache_prompt') is True and body.get('strata_checkpoint') is True,
           'pin on opted-out request')
    messages = body['messages']
    p.need(type(spec) is dict and spec.keys() == {'messages'} and type(spec['messages']) is int
           and 0 < spec['messages'] < len(messages), 'invalid shared message count')
    index = spec['messages'] - 1
    text = messages[index]['content']
    p.need(type(text) is str and len(text) > TAIL_CHARS, 'shared snapshot too short')
    return dict(body, strata_prefix={'message': index, 'chars': len(text) - TAIL_CHARS})


def scoped_screen(chat, fixtures):
    """Only the immutable sibling job declares a shared system message."""
    def sibling(body):
        if body['cache_prompt'] and body['strata_checkpoint']:
            body = dict(body, strata_prefix={'messages': 1})
        return chat(body)

    shared = p._Panel(sibling, fixtures)
    shared.cached()
    ordinary = p._Panel(chat, fixtures)
    for name, body, expected in prefix.branches(fixtures):
        row = ordinary.measure(name, body, warm=None)
        ordinary.score(p._answer(row['content'], expected))
    return dict(samples=shared.samples + ordinary.samples,
                fingerprints=shared.fingerprints | ordinary.fingerprints)


def _writers(arm):
    rows = arm['repairs']['rows']
    p.need(len(rows) == 16 and len({row['name'] for row in rows}) == 16, 'missing or duplicate repairs')
    writers = []
    for row in rows:
        call = row['calls'][0]
        p.need(call['role'] == 'writer' and type(call['cached']) is int and 0 <= call['cached'] <= call['n'],
               'missing or invalid first-writer evidence')
        writers.append((row['name'], call['cached']))
    return writers


def decide(left, trial, right):
    result = gate.decide(left, trial, right)
    metrics, reasons = result['metrics'], result['reasons']
    if 'verified_per_hour' not in metrics:
        return result  # The underlying screen already rejected the incomplete evidence.
    a, b, c = metrics['verified_per_hour']
    if b <= max(a, c):
        reasons.append('verified repairs per hour did not beat both controls')
    writers = [_writers(arm) for arm in (left, trial, right)]
    extra = []
    for i, ((x, before), (y, candidate), (z, after)) in enumerate(zip(*writers, strict=True)):
        p.need(x == y == z, 'unpaired repair writer')
        if i:  # The first repair seeds the shared snapshot.
            extra.append(candidate - max(before, after))
    metrics['extra_writer_cached_tokens'] = extra
    if min(extra) <= 0:
        reasons.append('no incremental reuse on one or more repeat writers')
    result['passed'] = not reasons
    return result
