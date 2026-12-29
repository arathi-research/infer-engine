"""Portable tests for the prefill-share worker boundary and native evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
from deep256_campaign_verifier import PREFILL, VERIFIER
from deep256_engine_ticket import Ticket
from deep256_panel import Invalid
import deep256_verifier_evidence as audit
from test_deep256_campaign_verifier import recorded


AUTO = 'deep256 prefill: auto 192 1 43 6400 230 180 18'
OFF = 'deep256 prefill: off 192 1 0 6400 278 215 0'


def arm(label):
    text, row, binding, tape, receipt = recorded()
    if not label.startswith('B'):
        text = '\n'.join(line for line in text.splitlines() if 'cta256:' not in line)
    if label.startswith('D'):
        marker = AUTO
    else:
        text = '\n'.join(line for line in text.splitlines() if not line.startswith(
            ('prefill: CPU share rule:', 'prefill: the CPU share is ON by default')))
        marker = OFF
    return text.replace('deep256 fixed: begin 0', marker+'\ndeep256 fixed: begin 0'), row, binding, tape, receipt


class PrefillControls(unittest.TestCase):
    def test_native_counters_require_real_cold_work_and_matching_policy(self):
        text, *args = arm('A1')
        proof = audit.native(text, *args, False, prompt_mode='off')
        self.assertEqual((proof['prefill']['cpu'], proof['prefill']['streamed']), (0, 278))
        late = text.replace(OFF+'\n', '')+'\n'+OFF
        for bad in (late, text+'\n'+OFF, text.replace(OFF, ''), text.replace(OFF, AUTO),
                    text.replace('off 192', 'off 191'), text.replace('off 192 1', 'off 192 2'),
                    text.replace('1 0 6400', '1 1 6400'), text.replace('215 0', '215 1'),
                    text.replace('278 215', '278 279'), text.replace('6400', '10240'),
                    text.replace('13 expert-pool', '12 expert-pool'),
                    text.replace('STRATA_VERIFY_DEVICE_HITS=1', 'STRATA_VERIFY_DEVICE_HITS=0'),
                    text+'\nprefill: the CPU share is ON by default',
                    text+'\nprefill: CPU share rule: unexpected'):
            with self.subTest(suffix=bad[-60:]), self.assertRaises(Invalid):
                audit.native(bad, *args, False, prompt_mode='off')
        default, *args = arm('D1')
        self.assertEqual(audit.native(default, *args, False, prompt_mode='auto')['prefill']['cpu'], 43)
        with self.assertRaises(Invalid):
            audit.native(default, *args, False)
        with self.assertRaises(Invalid):
            audit.native(default.replace(AUTO, OFF), *args, False, prompt_mode='off')

    def test_two_disabled_controls_gate_the_real_candidate_dispatch(self):
        trial = audit.Comparison(guard.PREFILL)
        for label in ('D1', 'D2', 'A1', 'A2', 'B1', 'B2', 'A3'):
            text, row, binding, tape, receipt = arm(label)
            if label == 'D2':
                receipt['windows'][0]['rows'][0]['logits_sha256'] = '8'*64
            stop = trial.add(label, text, row, binding, tape, receipt, ['c'*64]*192)
            self.assertEqual(stop, label == 'A3')
        outcome = trial.result(tape)
        self.assertEqual(outcome['status'], 'matched')
        self.assertFalse(outcome['passed'])  # diagnostics never qualify a deployment
        self.assertEqual(outcome['comparisons']['D1:D2']['verifier']['counts']['logits'], 1)
        self.assertEqual([a['t6_launches'] for a in outcome['arms'].values()], [0, 0, 0, 0, 3, 3, 0])

    def test_prompt_only_drift_stops_before_any_projection_comparison(self):
        trial = audit.Comparison(guard.PREFILL)
        for label in ('D1', 'D2', 'A1', 'A2'):
            text, row, binding, tape, receipt = arm(label)
            prompt = ['c'*64]*192
            if label == 'A2':
                prompt[25] = 'a'*64
            stop = trial.add(label, text, row, binding, tape, receipt, prompt)
        self.assertTrue(stop)
        result = trial.result(tape)
        self.assertEqual(result['stopped'], 'A2')
        self.assertEqual(result['comparisons']['A1:A2']['prompt'], dict(count=1, first=25))
        self.assertTrue(result['comparisons']['A1:A2']['verifier']['same'])
        with self.assertRaises(Invalid):
            trial.add('B1', *arm('B1'), prompt)

    def test_disabled_arm_cannot_inherit_default_or_change_decode(self):
        run = Path('/private/public-93-12345678')
        stock = dict(exe='/stock', extra_env={})
        pins = dict(A='a'*64, B='b'*64)
        plan = dict(run=str(run), cfg=stock, track=guard.PREFILL, issue=93, spec=dict(binaries=pins),
                    inputs={PREFILL.config(stock, run, k+'1')['exe']: dict(sha=v) for k, v in pins.items()})
        d, a, b = [PREFILL.config(stock, run, k) for k in ('D1', 'A1', 'B1')]
        self.assertNotIn('STRATA_PREFILL_CPU_SHARE', d['extra_env'])
        self.assertEqual(d['exe'], a['exe'])
        self.assertEqual(b['extra_env']['STRATA_PREFILL_CPU_SHARE'], '0')
        with patch.object(type(PREFILL.build), 'pins', return_value=pins):
            self.assertEqual(PREFILL.arm_digest(plan, 'D1', d), pins['A'])
            self.assertEqual(PREFILL.arm_digest(plan, 'A1', a), pins['A'])
            self.assertEqual(PREFILL.arm_digest(plan, 'B1', b), pins['B'])
            for k, v in [('STRATA_PREFILL_CPU_SHARE', 'auto'), ('STRATA_DETERMINISTIC', '1'),
                         ('STRATA_PREFILL_ROWS', '/wrong'), ('STRATA_VERIFY_DEVICE_HITS', '0')]:
                with self.subTest(key=k), self.assertRaises(Invalid):
                    PREFILL.arm_digest(plan, 'A1', dict(a, extra_env={**a['extra_env'], k: v}))
            with self.assertRaises(Invalid):
                PREFILL.arm_digest(plan, 'B1', dict(b, exe=a['exe']))
            with self.assertRaises(Invalid):
                VERIFIER.arm_digest(plan, 'A1', a)
            with self.assertRaises(Invalid):
                VERIFIER.config(stock, run, 'D1')

    def test_spent_ticket_survives_lost_journal_and_cannot_charge_91(self):
        with TemporaryDirectory() as name:
            grant = dict(run=name, issue=93, track=guard.PREFILL, boot='same', at=guard.clock())
            run = Path(name)
            with self.assertRaises(Invalid):
                Ticket(run, 'same', grant, VERIFIER.build)
            ticket = Ticket(run, 'same', grant, PREFILL.build)
            with self.assertRaises(Invalid):
                ticket.reserve(91, guard.VERIFIER, 'a'*64)
            start = ticket.reserve(93, guard.PREFILL, 'a'*64)
            self.assertEqual(start['seconds']-guard.RESERVE, 300)
            ticket.path.unlink()
            with self.assertRaises(Invalid):
                Ticket(run, 'same', grant, PREFILL.build)
