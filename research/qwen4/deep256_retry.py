"""Failure-only feedback. Prompts never contain checker output, case data or gold patches."""
import deep256_panel as p
import deep256_repairs as repairs
import deep256_retry_stats as stats

ORDER = ('direct', 'targeted', 'rescue', 'direct', 'rescue', 'targeted', 'direct')

# Public review questions, fixed before running. A mismatch does not disclose which case failed.
HINTS = {
    'utf8-clipping': 'Check the units of the fit test, the suffix reservation and any partial final code point.',
    'recursive-schema': 'Check empty objects, exact key sets, mixed valid/invalid properties and bool versus int.',
    'writer-overlap': 'Trace touching endpoints and self intersections; retain iteration order and multiplicity.',
    'deferred-wall': 'Trace nested, clipped and touching spans. Does a contained interval move the frontier back?',
    'subtree-deltas': 'Trace unchanged counters, positive swap-out with unchanged swap-in, and simultaneous reset and growth. Keep identity handling separate.',
    'launcher-options': 'Check presence versus truthiness for switches and empty values, and alias ordering.',
    'bracket-metric': 'Check which flank is stronger after converting latency to rate. Verify strict versus inclusive thresholds.',
    'cache-report': 'Trace zero and fully accepted drafts separately from invalid reports. Preserve cold and warm buckets.',
    'system-prefix': 'Compare the threshold for plain text and multipart Unicode. Ignore non-text parts and respect opt-outs.',
    'picker-availability': 'Trace unavailable versus unobserved, and distinguish missing proof from a busy picker.',
    'behavioral-gate': 'Check the scope of the secondary bounds and equality at the noise threshold.',
    'tool-contracts': 'Which lists must preserve source order and which must be sorted? Preserve repeated tools.',
    'slot-coverage': 'Trace a transport that merely touches one endpoint, and distinguish intersection from full coverage.',
    'batch-completeness': 'Check reports with partial eligibility and nonzero solves. Separate counts from timing eligibility.',
    'blocked-contrast': 'Revisit the threshold with the two blocked fractions swapped. Do not reverse the speed ratio.',
    'first-writer-latency': 'Compare writers starting at different offsets. Distinguish instant content from missing content.',
}


def feedback(task, reason):
    if reason == repairs.MISMATCH:
        return 'Contract mismatch. Revisit the original function, not just the previous patch. ' + HINTS[task.name]
    if reason == 'Return just one python fenced code block.':
        return 'Output format failed. Start with ```python on its own line. End with ``` on its own line. No prose or tests.'
    if reason == repairs.FAILURES['definition']:
        return 'Definition rejected. Copy the original def line exactly. Use only its existing operations and helpers.'
    p.need(reason in repairs.FAILURES.values() or reason in ('Expected a short replacement function.', 'Expected valid UTF-8.'),
           'unknown checker result')
    return reason + ' Keep the original structure and change only what is needed for this contract.'


def _signature(rows, first):
    return p.digest([(r['name'], [(c['role'], c['prompt'], c['answer'], c['end'], c['cap'], c['n'], c['out'], c['cached'])
                                  for c in (r['calls'][:1] if first else r['calls'])],
                      [(v['ok'], v['reason']) for v in (r['checks'][:1] if first else r['checks'])]) for r in rows])


def validate(batches):
    p.need(0 < len(batches) <= len(ORDER), 'unexpected batch count')
    first = _signature(batches[0]['rows'], True)
    repeats = {}
    for batch, mode in zip(batches, ORDER):
        rows = batch['rows']
        p.need(batch['mode'] == mode and len(rows) == len({r['name'] for r in rows}) == 16, 'wrong batch')
        for row in rows:
            retry = not row['checks'][0]['ok']
            roles = ['writer']
            if retry:
                if mode == 'rescue':
                    roles.append('reviewer')
                roles.append('retry')
            p.need(row['mode'] == mode and [c['role'] for c in row['calls']] == roles
                   and len(row['checks']) == 1+retry, 'wrong retry path')
            p.need(all(c['cached'] == rows[0]['calls'][0]['cached'] and c['cached'] >= 220000
                       for c in row['calls']), 'prefix drift')
        p.need(_signature(rows, True) == first, 'unpaired initial submissions')
        full = _signature(rows, False)
        p.need(repeats.setdefault(mode, full) == full, 'divergent repeated policy')


def decide(batches):
    validate(batches)
    p.need(len(batches) == len(ORDER), 'incomplete block')
    a,b,c,d,e,f,g = (batch['rows'] for batch in batches)
    return dict(targeted=[stats.compare(a,b,d), stats.compare(d,f,g)],
                rescue=[stats.compare(a,c,d), stats.compare(d,e,g)],
                reviewer_increment=[stats.compare(b,c,b), stats.compare(f,e,f)])
