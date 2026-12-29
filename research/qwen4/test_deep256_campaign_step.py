"""Exercise timed verification with actual draft boundaries and a scripted reply."""
from pathlib import Path
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
from deep256_campaign_verifier import STEP, PREFILL
from deep256_engine_ticket import ticket
from deep256_panel import Invalid
import deep256_step_score as steps
import deep256_verifier_evidence as audit
from deep256_verifier_rows import schedule
from test_deep256_campaign_prefill import arm
from test_deep256_step_score import wire


def timed(label):
    startup, writer, binding, tape, _ = arm('A1')
    startup = startup.split('deep256 fixed: begin', 1)[0]
    h = guard.digest
    teacher = [*range(1001, 1063), 248046]
    shape, windows, inputs = [], [], []
    for w in schedule(list(range(193)), teacher):
        work = w.pop('inputs')
        shape.append(dict(w, input_sha256=h(work)))
        picks = teacher[w['p']-192:w['p']-192+w['t']]
        picks.extend([0]*(w['t']-len(picks)))
        entries = [dict(input_sha256=h(x), pick_sha256=h(y), logits_sha256=h([x, y]))
                   for x, y in zip(work, picks, strict=True)]
        inputs.extend(r['input_sha256'] for r in entries)
        would = next((i for i, (x, y) in enumerate(zip(work[1:], picks)) if x != y), len(work)-1)
        windows.append(dict(shape[-1], rows=entries, matched=w['k'], would_accept=would))
    tape.update(shape=shape, teacher=list(map(h, teacher)), inputs=h(inputs))
    reduced = dict(version=2, windows=windows, matched=63, would_accept=sum(w['would_accept'] for w in windows))
    writer['out'] = 63
    writer['native'].update(predicted_n=63, draft_n=70, draft_n_accepted=48)
    log = startup + wire(label, 1000000 if label.startswith('A') else 900000, windows=shape) + '''
strata follow: 63 rows on the forced text, 63 of their picks were the forced token (100.00%)
strata serve: prompt 193 tokens = 0 reused + 193 read in 144 ms (1340.3 tok/s), 63 generated in 100 ms (630.0 tok/s), drafts accepted 48 of 70, 0 checkpoints
strata serve: decode expert cache hit rate: 90.0% (24480 hits / 27200 lookups)
strata serve: suffix drafts: 14 windows, 48 of 70 drafts accepted'''
    return log, writer, binding, tape, reduced, [h(x) for x in range(192)]


def bracket():
    _, _, _, _, receipt, prompt = timed('A1')
    reference = dict(digest=guard.digest(receipt), prompt_sha256=guard.digest(prompt))
    return audit.comparison(dict(track=guard.STEP, spec=dict(reference=reference)))


class TimedVerifier(unittest.TestCase):
    def test_scoring_requires_the_bracket_and_independent_instrumented_pair(self):
        trial = bracket()
        for label in ('A1', 'B1', 'B2', 'A2', 'A3', 'B3'):
            record = timed(label)
            self.assertFalse(trial.add(label, *record))
            if label == 'A2':
                with self.assertRaises(Invalid):
                    trial.result(record[3])
        result = trial.result(record[3])
        self.assertTrue(result['timing']['lead'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['arms']['B3']['timing']['spans']['widths']['8192']['count'], 140)
        self.assertNotIn('spans', result['arms']['B1']['timing'])
        with self.assertRaises(Invalid):
            trial.add('B3', *record)

    def test_first_control_must_reproduce_the_prior_untapped_outputs(self):
        for target in ('prompt', 'logit', 'rejected pick'):
            log, writer, binding, tape, receipt, prompt = timed('A1')
            if target == 'prompt':
                prompt[0] = guard.digest('different')
            else:
                tail = receipt['windows'][2]['rows'][-1]
                tail['logits_sha256' if target == 'logit' else 'pick_sha256'] = guard.digest('different')
            trial = bracket()
            self.assertTrue(trial.add('A1', log, writer, binding, tape, receipt, prompt))
            verdict = trial.result(tape)
            self.assertEqual(verdict['changed'], ['prompt_sha256' if target == 'prompt' else 'digest'])
            self.assertIsNone(verdict['timing'])
            with self.assertRaises(Invalid):
                trial.add('B1', *timed('B1'))

    def test_equal_output_is_insufficient_if_the_work_changed(self):
        base, *rest = timed('B1')
        for old, new, expected in [('24480 hits', '24481 hits', 'hits'), ('9400 slots', '9399 slots', 'expert_slots'),
                                   ('6400 278', '6401 278', 'prefill')]:
            trial = bracket()
            trial.add('A1', *timed('A1'))
            with self.subTest(field=expected):
                self.assertTrue(trial.add('B1', base.replace(old, new), *rest))
                self.assertEqual(trial.result(rest[2])['changed'], [expected])

    def test_reject_taps_wrong_order_and_impossible_elapsed_time(self):
        base, *rest = timed('A1')
        for text in (base+'\nstrata: STRATA_TAP_FILE active', base.replace('A 1000000 ', 'A 20000000 '),
                     base.replace('deep256 prefill: off', 'deep256 prefill: auto')):
            with self.assertRaises(Invalid):
                bracket().add('A1', text, *rest)
        with self.assertRaises(Invalid):
            bracket().add('B1', *timed('B1'))
        with self.assertRaises(Invalid):
            audit.validate_tape(rest[3], rest[2])

    def test_image_and_probe_binding(self):
        run = Path('/private/public-95-12345678')
        stock = dict(exe='/stock', extra_env={})
        pins = dict(A='a'*64, B='b'*64)
        plan = dict(run=str(run), cfg=stock, track=guard.STEP, issue=95, spec=dict(binaries=pins),
                    inputs={STEP.config(stock, run, k+'1')['exe']: dict(sha=v) for k, v in pins.items()})
        self.assertNotEqual(ticket(run, STEP.build), ticket(run, PREFILL.build))
        with patch.object(type(STEP.build), 'pins', return_value=pins):
            for label in steps.ORDER:
                cfg = STEP.config(stock, run, label)
                self.assertEqual(STEP.arm_digest(plan, label, cfg), pins[label[0]])
                env = cfg['extra_env']
                self.assertNotIn('STRATA_TAP_FILE', env)
                self.assertEqual(env['STRATA_PREFILL_CPU_SHARE'], '0')
                self.assertEqual(env.get('STRATA_STEP_SPANS'), '1' if label in ('A3', 'B3') else None)
                for name in ('STRATA_STEP_SPANS', 'STRATA_TAP_FILE', 'STRATA_PREFILL_CPU_SHARE'):
                    bad = dict(env)
                    if name in bad:
                        del bad[name]
                    else:
                        bad[name] = '1'
                    with self.assertRaises(Invalid):
                        STEP.arm_digest(plan, label, dict(cfg, extra_env=bad))
