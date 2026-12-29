"""Join scripted commits to unforced predictions and measured graph launches."""
import os
import re

import deep256_campaign_exposure as exposure
import deep256_campaign_guard as guard
import deep256_campaign_placement as placement
import deep256_cta_evidence as cta
import deep256_cta_panel as panel
import deep256_isolation as isolation
from deep256_isolation import handoff
from deep256_panel import need
import deep256_prefill_series as prefill
import deep256_step_score as steps
import deep256_verifier_rows as rows

ORDER = ('A1', 'A2', 'B1', 'B2', 'A3')
RAW = ('rows.tmp', 'layers.tmp')
FORCE = 'continuation.tmp'
PROMPT = 'prefill.tmp'
_PREFILL = re.compile(r'deep256 prefill: (auto|off)' + r' ([0-9]{1,6})'*7)
_FOLLOW = re.compile(r'strata follow: (\d+) rows on the forced text, (\d+) of their picks were the forced token '
                     r'\(([0-9]+\.[0-9]{2})%\)')


def dispatch(text, shape, candidate):
    """The T6 graph captured at startup does not prove execution on a decode input."""
    expected = []
    for w in shape:
        expected.append(f"deep256 fixed: begin {w['i']} {w['p']} {w['t']}")
        if candidate and w['t'] == 6:
            expected.append((100, 10))
        expected.append(f"deep256 fixed: commit {w['i']} {w['k']}")
    markers = []
    serial = 0
    for line in text.splitlines():
        if 'deep256 fixed:' in line:
            markers.append(line.strip())
        elif 'deep256 cta256:' in line:
            launch = cta._LAUNCH.fullmatch(line.strip())
            need(candidate and launch, 'unexpected graph image or native graph failure')
            seq, small, large = map(int, launch.groups())
            serial += 1
            need(seq == serial and (small, large) in ((100, 10), (200, 20)), 'graph sequence or node count drift')
            if markers:
                markers.append((small, large))
    need(markers == expected, 'missing, reordered or extra verifier markers or launches')
    return len(shape)-1 if candidate else 0


def validate_tape(receipt, tape, *, tapped=True):
    """Recompute both acceptance totals from private equality labels, not the emitted string."""
    rows.validate(receipt, tape['shape'], tapped=tapped)
    actual = []
    cursor = 0
    for w in receipt['windows']:
        inputs = [r['input_sha256'] for r in w['rows']]
        picks = [r['pick_sha256'] for r in w['rows']]
        actual.extend(inputs)
        would = next((j for j, (pick, token) in enumerate(zip(picks, inputs[1:])) if pick != token), w['t']-1)
        teacher = tape['teacher'][cursor:cursor+w['k']]
        matches = sum(pick == token for pick, token in zip(picks, teacher))
        need(len(teacher) == w['k'] and matches == w['matched'] and would == w['would_accept'],
             'greedy agreement or acceptance boundary drift')
        cursor += w['k']
    need(cursor == len(tape['teacher']) and guard.digest(actual) == tape['inputs'], 'changed verifier inputs')


def _prefill(lines, mode):
    markers = [line for line in lines if 'deep256 prefill' in line]
    need(len(markers) == 1, 'missing or repeated prefill witness')
    match = _PREFILL.fullmatch(markers[0])
    need(match and match[1] == mode and lines.index(markers[0]) < lines.index('deep256 fixed: begin 0 192 1'),
         'wrong prompt policy or late prefill witness')
    tokens, chunks, cpu, resident, streamed, dma, readings = map(int, match.groups()[1:])
    # These are expert-layer groups, not routed tokens. A single chunk
    # visits at most 40 * 256 such groups, with DMA a subset of streams.
    need(tokens == 192 and chunks == 1 and 0 < resident+streamed+cpu <= 10240 and dma <= streamed and
         readings <= 40 and (mode == 'auto' or cpu == readings == 0), 'invalid prompt work counters')
    return dict(mode=mode, tokens=tokens, chunks=chunks, cpu=cpu, resident=resident,
                streamed=streamed, dma=dma, readings=readings)


def native(text, row, binding, tape, receipt, candidate, *, prompt_mode=None, step_label=None):
    validate_tape(receipt, tape, tapped=step_label is None)
    panel._receipt(row, binding, limit=tape['deadline_s'])
    shape = tape['shape']
    if step_label is not None:
        need(prompt_mode == 'off' and candidate == step_label.startswith('B') and
             'STRATA_TAP_FILE' not in text, 'different step mode or active layer dump')
        timing = steps.parse(text, shape, step_label)
        need(sum(timing['ns']) <= row['reply_s']*1e9 and
             sum(timing['ns'][1:]) <= (row['native']['predicted_ms']+1)*1e6,
             'verifier time exceeds enclosing request')
        launches = timing['projections'] if candidate else 0
    else:
        launches = dispatch(text, shape, candidate)
    tokens, offered = len(tape['teacher']), (len(shape)-1)*5
    accepted = tokens-len(shape)
    counts = (binding['n'], 0, binding['n'], tokens, accepted, offered)
    need(row['answer'] == tape['answer'] and row['out'] == tokens and
         exposure._matches(row['native'], exposure._DRAFT_KEYS, (offered, accepted)) and
         list(exposure._summaries(text)) == [(counts, (len(shape)-1, accepted, offered))],
         'unmatched scripted answer, prompt or suffix counts')
    lines = [' '.join(line.split()) for line in text.splitlines()]
    follow = placement._one(lines, 'strata follow:', _FOLLOW)
    need(int(follow[1]) == tokens and int(follow[2]) == receipt['matched'] and
         abs(float(follow[3]) - 100*receipt['matched']/tokens) <= 0.00501, 'native unforced pick count drift')
    profile = placement._profile(lines, gpu_misses=False, prompt_cpu=prompt_mode != 'off')
    hit = placement._one(lines, 'strata serve: decode expert cache hit rate', placement._HITS)
    hits, total, offload = placement.decode_counts(hit[0])
    need(profile['experts'] == 10240 and not offload and total == 320*sum(w['t'] for w in shape) and
         any(s.startswith('native dense: STRATA_Q8_INPLACE=1 packed 190 Q8_0 matrices in-place ') for s in lines),
         'different packed loader or decode work')
    proof = dict(expert_slots=profile['expert_slots'], hits=hits, lookups=total, t6_launches=launches,
                 matched=receipt['matched'], would_accept=receipt['would_accept'], digest=guard.digest(receipt))
    if step_label is not None:
        proof['timing'] = timing
    if prompt_mode is not None:
        proof['prefill'] = _prefill(lines, prompt_mode)
    else:
        need('deep256 prefill' not in text, 'unexpected prefill witness')
    return proof


def compare(reference, observed, baseline, current):
    need(baseline['expert_slots'] == current['expert_slots'], 'different expert placement capacity')
    return rows.compare(reference, observed)


def order(track):
    return {guard.VERIFIER: ORDER, guard.PREFILL: prefill.ORDER, guard.STEP: steps.ORDER}[track]


def comparison(plan):
    if plan['track'] == guard.STEP:
        return StepComparison(plan['spec']['reference'])
    return Comparison(plan['track'])


class StepComparison:
    """A timing sample is usable only after equivalence to the prior control."""
    order = steps.ORDER
    raw = (*RAW, PROMPT)

    def __init__(self, reference):
        self.reference = reference
        self.arms = {}
        self.stopped = None
        self.changed = []

    def add(self, label, text, writer, binding, tape, receipt, prompt):
        need(not self.stopped and len(self.arms) < len(self.order) and label == self.order[len(self.arms)],
             'unexpected timed verifier arm')
        proof = native(text, writer, binding, tape, receipt, label.startswith('B'),
                       prompt_mode='off', step_label=label)
        proof['prompt_sha256'] = guard.digest(prompt)
        self.arms[label] = proof
        # The first timed stock image drops the layer dump. Check it against
        # #93 as well as requiring identical placement on the six new starts.
        self.changed = [k for k in ('digest', 'prompt_sha256') if proof[k] != self.reference[k]]
        self.changed.extend(k for k in ('expert_slots', 'prefill', 'hits', 'lookups')
                            if proof[k] != self.arms['A1'][k])
        if self.changed:
            self.stopped = label
        return bool(self.stopped)

    def result(self, tape):
        need(self.stopped or tuple(self.arms) == self.order, 'incomplete timing bracket')
        timing = None if self.stopped else steps.score({k: a['timing'] for k, a in self.arms.items()})
        return _result(tape, self.arms, status='mismatch' if self.stopped else 'matched',
                       stopped=self.stopped, changed=self.changed, timing=timing)


def _result(tape, arms, **verdict):
    return dict(passed=False, **verdict, order=list(arms), arms=arms,
                tokens=len(tape['teacher']), rows=sum(w['t'] for w in tape['shape']),
                forced_accepted=len(tape['teacher'])-len(tape['shape']), offers=5*(len(tape['shape'])-1))


class Comparison:
    """Apply exactly the same prefix and stop rules live and on sealed replay."""

    def __init__(self, track):
        self.series = prefill.Series() if track == guard.PREFILL else None
        self.order = order(track)
        self.raw = (*RAW, PROMPT) if self.series else RAW
        self.arms = {}
        self.comparisons = {}
        self.stopped = None

    def add(self, label, text, writer, binding, tape, receipt, prompt):
        need(not self.stopped and len(self.arms) < len(self.order) and label == self.order[len(self.arms)],
             'unexpected verifier arm')
        mode = ('auto' if label.startswith('D') else 'off') if self.series else None
        proof = native(text, writer, binding, tape, receipt, label.startswith('B'), prompt_mode=mode)
        self.arms[label] = proof
        if self.series:
            proof['prompt_sha256'] = guard.digest(prompt)
            if self.series.add(label, prompt, receipt, proof):
                self.stopped = label
            return bool(self.stopped)
        if label == 'A1':
            self.reference = receipt
        else:
            delta = compare(self.reference, receipt, self.arms['A1'], proof)
            self.comparisons[label] = delta
            if not delta['same']:
                self.stopped = label
        return bool(self.stopped)

    def result(self, tape):
        if self.series:
            verdict = self.series.result()
        else:
            need(self.stopped or tuple(self.arms) == ORDER, 'incomplete replay without a divergence')
            status = ('identical' if not self.stopped else
                      'stock_drift' if self.stopped.startswith('A') else 'candidate_difference')
            verdict = dict(status=status, stopped=self.stopped, comparisons=self.comparisons)
        return _result(tape, self.arms, **verdict)


def _panel(saved):
    return [saved['writer']]


def review(evidence, plan, start, finish, digest):
    before, after = handoff._restored(evidence, start['boot'])
    need(before == plan['predecessor'] and guard._time(evidence.sealed('comparison/router-closed.json')['at']),
         'stock or listener handoff drift')
    isolation.verify_pollers(evidence, 'comparison/', start['at'], finish['at'], track=plan['track'])
    host = handoff._Host(evidence.sealed('comparison/paging.json'), start['boot'], finish['elapsed'], clean=True)
    handoff._stock_release(evidence, before, host)
    owners = {before['invocation'], after['invocation']}
    work = evidence.run/'comparison'
    labels = {p.name for p in work.iterdir() if p.is_dir()}
    trial = comparison(plan)
    order = trial.order[:len(labels)]
    need(len(order) >= (1 if plan['track'] == guard.STEP else 2) and
         labels == set(order) and not os.path.lexists(work/FORCE),
         'unexpected replay prefix or continuation residue')
    tape = plan['spec']['tape']
    for label in order:
        need(not any(os.path.lexists(work/label/n) for n in trial.raw), 'retained raw captures')
        saved, text, safety = cta.released(evidence, plan, label, digest, host, owners, _panel)
        if plan['track'] == guard.STEP:
            need(saved['ready'] is None, 'timed worker had layer taps')
        receipt = evidence.sealed(f'comparison/{label}/fingerprints.json')
        prompt = evidence.sealed(f'comparison/{label}/prompt.json') if PROMPT in trial.raw else None
        stop = trial.add(label, text, saved['writer'], plan['cases'][1], tape, receipt, prompt)
        need(not stop or label == order[-1], 'continued past the stop condition')
        trial.arms[label].update(safety)
    return trial.result(tape)
