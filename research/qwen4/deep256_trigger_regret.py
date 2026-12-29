"""Observed first-writer trigger regret, without imputing repair outcomes."""

DOMAINS = ('dispatch', 'settlement')
STARTS = ('S1', 'S2')
WRITERS = ('full', 'short')


def _counts(rows):
    counts = dict(cases=0, prompt_tokens=0, output_tokens=0, public_fail=0,
                  silent_fail=0, public_escalations=0, extra_escalations=0,
                  true_detections=0, silent_detections=0, correct_reroutes=0,
                  untouched=0, untouched_silent_failures=0)
    for row in rows:
        primary, probe, verified = row['primary'], row['probe'], row['verified']
        public_fail = not primary
        silent = primary and not verified
        extra = primary and not probe
        escalated = public_fail or extra
        counts['cases'] += 1
        counts['prompt_tokens'] += row['n']
        counts['output_tokens'] += row['out']
        counts['public_fail'] += public_fail
        counts['silent_fail'] += silent
        counts['public_escalations'] += public_fail
        counts['extra_escalations'] += extra
        counts['true_detections'] += escalated and not verified
        counts['silent_detections'] += extra and silent
        counts['correct_reroutes'] += extra and verified
        counts['untouched'] += not escalated
        counts['untouched_silent_failures'] += silent and not extra
    return counts


def _metrics(counts):
    c = counts.copy()
    public = c['public_escalations']
    extra = c['extra_escalations']
    silent = c['silent_fail']
    c['public_only'] = dict(escalations=public, true_detections=public,
                            correct_reroutes=0, untouched=c['cases'] - public,
                            unseen_silent_failures=silent,
                            precision=1.0 if public else None,
                            silent_coverage=0.0 if silent else None)
    escalations = public + extra
    c['primary_plus_probe'] = dict(
        escalations=escalations, true_detections=c['true_detections'],
        correct_reroutes=c['correct_reroutes'], untouched=c['untouched'],
        unseen_silent_failures=c['untouched_silent_failures'],
        precision=c['true_detections'] / escalations if escalations else None,
        extra_precision=c['silent_detections'] / extra if extra else None,
        silent_coverage=c['silent_detections'] / silent if silent else None)
    c['missing_silent_exposure'] = silent == 0
    return c


def _evaluate(groups):
    starts = {}
    totals = {domain: {writer: [] for writer in WRITERS} for domain in DOMAINS}
    for label in STARTS:
        starts[label] = {}
        for domain in DOMAINS:
            starts[label][domain] = {}
            for writer in WRITERS:
                rows = [task[writer] for task in groups[label][domain].values()]
                totals[domain][writer].extend(rows)
                starts[label][domain][writer] = _metrics(_counts(rows))
    aggregate = {domain: {writer: _metrics(_counts(totals[domain][writer]))
                          for writer in WRITERS} for domain in DOMAINS}
    domain_gates = {}
    for domain in DOMAINS:
        short = aggregate[domain]['short']
        domain_gates[domain] = (not short['missing_silent_exposure']
                                and short['silent_detections'] * 2 >= short['silent_fail']
                                and short['correct_reroutes'] == 0)
    return dict(starts=starts, aggregate=aggregate, domain_gates=domain_gates,
                screen=all(domain_gates.values()))


def study(source):
    from deep256_dual_inputs import hard

    groups, _timed, evidence = hard(source)
    result = _evaluate(groups)
    result['evidence_sha256'] = evidence
    return result
