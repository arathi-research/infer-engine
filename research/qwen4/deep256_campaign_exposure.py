"""Bind serial draft exposure to uncached request receipts, not launch flags."""
import re

from deep256_panel import Invalid, need

_WRITERS = 22
_DRAFT_KEYS = ('draft_n', 'draft_n_accepted')
# Keep the evidence lines (including malformed ones), not prompt chunk/room diagnostics.
_EVIDENCE = re.compile(
    r'^[ \t]*strata[ \t]+serve:[ \t]*(?:prompt\b(?![ \t]+(?:chunk|room)\b)|suffix\b|lookup[ \t]+chain\b)[^\r\n]*',
    re.MULTILINE,
)
_COUNT = r'([0-9]{1,19})'
_TIME = r'[0-9]+ ms \([0-9]+\.[0-9] tok/s\)'
_PROMPT = re.compile(
    rf'strata serve: prompt {_COUNT} tokens = {_COUNT} reused \+ {_COUNT} read in {_TIME}, '
    rf'{_COUNT} generated in {_TIME}, drafts accepted {_COUNT} of {_COUNT}, [0-9]+ checkpoints'
)
_SUFFIX = re.compile(rf'strata serve: suffix drafts: {_COUNT} windows, {_COUNT} of {_COUNT} drafts accepted')


def _summaries(log):
    prompt = suffix = None
    for evidence in _EVIDENCE.finditer(log):
        line = ' '.join(evidence[0].split())
        if match := _PROMPT.fullmatch(line):
            if prompt is not None:
                yield prompt, suffix
            prompt, suffix = tuple(map(int, match.groups())), None
        elif match := _SUFFIX.fullmatch(line):
            # Native prints suffix counters after the summary, possibly after other diagnostics.
            need(prompt is not None and suffix is None, 'orphan or duplicate suffix counters')
            suffix = tuple(map(int, match.groups()))
        else:
            # A cancelled/partial prompt is not a completed summary. Lookup chaining, even with
            # zero offers, is outside this experiment and would invalidate the non-suffix split.
            raise Invalid('malformed or unexpected native exposure evidence')
    if prompt is not None:
        yield prompt, suffix


def _matches(obj, keys, expected):
    if not isinstance(obj, dict):
        return False
    return all(type(value := obj.get(k)) is int and value == n for k, n in zip(keys, expected, strict=True))


def audit(mode, log, rows):
    """Audit one released worker's warm-up, 22 ordered writers, and tool; return aggregates only."""
    need(mode in ('S', 'M', 'N'), 'unknown exposure mode')
    need(isinstance(log, str) and isinstance(rows, list) and len(rows) == _WRITERS + 2,
         'incomplete exposure inputs')
    totals = dict(offered=0, accepted=0, suffix_offered=0, suffix_accepted=0, suffix_windows=0,
                  offers_by_writer=0, suffix_offers_by_writer=0, non_suffix_offers_by_writer=0,
                  sse_draft_rows=0)
    summaries = _summaries(log)
    names = {'warm', 'tool'}
    for i, row in enumerate(rows):
        writer = 0 < i <= _WRITERS
        name = row.get('name') if isinstance(row, dict) else None
        if writer:
            need(isinstance(name, str) and bool(name) and name not in names, 'invalid writer roster')
            names.add(name)
        else:
            need(name == ('warm' if i == 0 else 'tool'), 'wrong warm-up or tool position')

        record = next(summaries, None)
        need(record is not None, 'missing native prompt summary')
        (prompt, reused, fresh, out, accepted, offered), suffix = record
        need(prompt == fresh > 0 and reused == 0 and out > 0 and accepted <= min(offered, out),
             'inconsistent uncached native summary')
        need(_matches(row, ('n', 'cached', 'out'), (prompt, reused, out))
             and _matches(row.get('native'), ('prompt_n', 'cache_n', 'predicted_n'), (fresh, reused, out)),
             'request/log token count mismatch')
        native = row['native']
        if any(k in native for k in _DRAFT_KEYS):
            need(_matches(native, _DRAFT_KEYS, (offered, accepted)), 'request/log draft count mismatch')
            totals['sse_draft_rows'] += 1
        else:
            need(offered == 0, 'missing SSE draft evidence for positive native offers')

        windows, suffix_accepted, suffix_offered = suffix or (0, 0, 0)
        non_suffix = offered - suffix_offered
        if suffix is not None:
            need(0 < windows <= suffix_offered <= offered and suffix_accepted <= min(suffix_offered, accepted)
                 and accepted - suffix_accepted <= non_suffix, 'inconsistent suffix counters')
        if mode == 'N':
            need(offered == 0, 'draft offers in no-draft mode')
        elif mode == 'M':
            need(suffix is None, 'suffix offers in lookup-off mode')
        if writer:
            need(mode == 'N' or offered > 0, 'writer without draft offers')
            totals['offers_by_writer'] += offered > 0
            totals['suffix_offers_by_writer'] += suffix_offered > 0
            totals['non_suffix_offers_by_writer'] += non_suffix > 0
        totals['offered'] += offered
        totals['accepted'] += accepted
        totals['suffix_offered'] += suffix_offered
        totals['suffix_accepted'] += suffix_accepted
        totals['suffix_windows'] += windows

    need(next(summaries, None) is None, 'extra native prompt summary')
    if mode == 'S':
        need(totals['suffix_offers_by_writer'] > 0 and totals['non_suffix_offers_by_writer'] > 0,
             'stock writers did not expose both draft sources')
    totals['non_suffix_offered'] = totals['offered'] - totals['suffix_offered']
    totals['non_suffix_accepted'] = totals['accepted'] - totals['suffix_accepted']
    return totals
