"""Portable fixed-work admission, evidence and stop-gate cases."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
from deep256_campaign_verifier import VERIFIER as study
from deep256_engine_ticket import Ticket
from deep256_panel import Invalid
import deep256_verifier_evidence as audit
from deep256_verifier_rows import schedule
from test_deep256_campaign_placement import panel


def recorded():
    teacher = [*range(40, 51), 248046]
    windows = schedule(list(range(193)), teacher)
    shape, entries, tokens = [], [], []
    lines, _ = panel()
    log = lines[:9] + ['native dense: STRATA_Q8_INPLACE=1 packed 190 Q8_0 matrices in-place (658.8 MiB)',
                       'deep256 cta256: launch 1 200 20']
    h = guard.digest
    q = 0
    for w in windows:
        i, p, t, k = (w[x] for x in ('i', 'p', 't', 'k'))
        log.append(f'deep256 fixed: begin {i} {p} {t}')
        if i:
            log.append(f'deep256 cta256: launch {1+i} 100 10')
        log.append(f'deep256 fixed: commit {i} {k}')
        shape.append(dict(i=i, p=p, t=t, k=k, input_sha256=h(w['inputs'])))
        tokens.extend(map(h, w['inputs']))
        choices = [teacher[q+j] if q+j < len(teacher) else 0 for j in range(t)]
        rows = [dict(input_sha256=h(token), pick_sha256=h(pick), logits_sha256=h('logit'),
                     layer_sha256=[h('layer')]*39) for token, pick in zip(w['inputs'], choices, strict=True)]
        entries.append(dict(shape[-1], rows=rows, matched=k, would_accept=[0, 5, 2, 2][i]))
        q += k
    tape = dict(shape=shape, teacher=list(map(h, teacher)), answer=h('reply'), inputs=h(tokens), deadline_s=25)
    receipt = dict(version=1, windows=entries, matched=12, would_accept=9)
    log += ['strata follow: 12 rows on the forced text, 12 of their picks were the forced token (100.00%)',
            'strata serve: prompt 193 tokens = 0 reused + 193 read in 144 ms (1340.3 tok/s), '
            '12 generated in 100 ms (120.0 tok/s), drafts accepted 8 of 15, 0 checkpoints',
            'strata serve: decode expert cache hit rate: 90.0% (5472 hits / 6080 lookups)',
            'strata serve: suffix drafts: 3 windows, 8 of 15 drafts accepted']
    binding = dict(name='utf8-clipping', request=h('request'), render=h('prompt'), n=193, cap=768)
    row = dict(name=binding['name'], request=h('request'), prompt=h('prompt'), answer=tape['answer'],
               finish='stop', n=193, out=12, cached=0, thought=0, queue_s=0, ttft_s=.15, visible_ttft_s=.16,
               reply_s=.25, native=dict(prompt_n=193, predicted_n=12, cache_n=0, draft_n=15,
                                        draft_n_accepted=8, prompt_ms=144, predicted_ms=100))
    return '\n'.join(log), row, binding, tape, receipt


class FixedVerifier(unittest.TestCase):
    def test_prefill_launch_does_not_count_and_each_t6_needs_both_widths(self):
        log, row, binding, tape, receipt = recorded()
        proof = audit.native(log, row, binding, tape, receipt, True)
        self.assertEqual((proof['t6_launches'], proof['would_accept'], proof['lookups']), (3, 9, 6080))
        stock = '\n'.join(line for line in log.splitlines() if 'cta256:' not in line)
        self.assertEqual(audit.native(stock, row, binding, tape, receipt, False)['t6_launches'], 0)
        with self.assertRaises(Invalid):
            audit.native(log, row, binding, tape, receipt, False)
        for a, b in [('launch 3 100', 'launch 2 100'), ('launch 4 100 10', 'launch 4 100 0'),
                     ('deep256 cta256: launch 4 100 10', ''), ('begin 3 202', 'begin 3 203'),
                     ('commit 2 3', 'commit 2 6'), ('12 of their', '11 of their'),
                     ('8 of 15 drafts', '9 of 15 drafts'), ('5472 hits / 6080', '5760 hits / 6400')]:
            with self.subTest(a=a), self.assertRaises(Invalid):
                audit.native(log.replace(a, b), row, binding, tape, receipt, True)

    def test_scripted_reply_cannot_mask_changed_greedy_picks_or_proposals(self):
        _, _, _, tape, receipt = recorded()
        for key in ('pick_sha256', 'input_sha256'):
            fake = deepcopy(receipt)
            fake['windows'][1]['rows'][0][key] = guard.digest(99)
            with self.subTest(key=key), self.assertRaises(Invalid):
                audit.validate_tape(fake, tape)
        changed = deepcopy(receipt)
        changed['windows'][2]['rows'][5]['logits_sha256'] = guard.digest('changed rejected tail')
        proof = {'expert_slots': 9398}
        contrast = audit.compare(receipt, changed, proof, proof)
        self.assertFalse(contrast['same'])
        self.assertEqual(contrast['first'], dict(kind='logits', window=2, row=5, position=204, layer=None))
        with self.assertRaises(Invalid):
            audit.compare(receipt, receipt, proof, dict(expert_slots=9400))

    def test_crossed_image_diagnostics_or_label_do_not_run(self):
        run = Path('/private/public-91-12345678')
        stock = dict(exe='/stock', extra_env={})
        pins = dict(A='a'*64, B='b'*64)
        plan = dict(run=str(run), cfg=stock, track=study.build.TRACK, issue=91, spec=dict(binaries=pins),
                    inputs={study.config(stock, run, k+'1')['exe']: dict(sha=v) for k, v in pins.items()})
        with patch.object(type(study.build), 'pins', return_value=pins):
            a = study.config(stock, run, 'A1')
            b = study.config(stock, run, 'B1')
            self.assertEqual(study.arm_digest(plan, 'A1', a), pins['A'])
            self.assertEqual(study.arm_digest(plan, 'B1', b), pins['B'])
            for k, cfg in [('A1', b), ('B1', a), ('A2', a), ('A1', stock), ('B3', b),
                           ('A1', dict(a, extra_env=dict(a['extra_env'], STRATA_LOGITS_DUMP='unsafe')))]:
                with self.subTest(k=k), self.assertRaises(Invalid):
                    study.arm_digest(plan, k, cfg)

    def test_private_witness_survives_loss_of_journal_and_excludes_other_studies(self):
        with TemporaryDirectory() as name:
            run = Path(name)
            grant = dict(run=name, issue=91, track=study.build.TRACK, boot='same', at=guard.clock())
            ticket = Ticket(run, 'same', grant, study.build)
            with self.assertRaises(Invalid):
                ticket.reserve(89, guard.ENGINE, 'b'*64)
            start = ticket.reserve(91, study.build.TRACK, 'a'*64)
            self.assertEqual(start['seconds']-guard.RESERVE, 300)
            ticket.path.unlink()
            with self.assertRaises(Invalid):
                Ticket(run, 'same', grant, study.build)
