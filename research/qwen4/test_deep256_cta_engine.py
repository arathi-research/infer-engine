"""Portable checks of the isolated launcher and post-release evidence boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import deep256_campaign_engine as engine
import deep256_campaign_guard as guard
import deep256_cta_evidence as audit
from deep256_engine_ticket import Ticket
import deep256_isolation as iso
from deep256_panel import Invalid
from test_deep256_campaign_placement import panel as cached_panel
from test_deep256_isolation import collectors


def native_panel():
    lines, rows = cached_panel()
    lines.insert(0, 'native dense: STRATA_Q8_INPLACE=1 packed 190 Q8_0 matrices in-place (658.8 MiB, +0.0 MiB VRAM)')
    for r in rows:
        r['native'].update(draft_n=3, draft_n_accepted=0)
    lines.append('strata serve: suffix drafts: 1 windows, 0 of 1 drafts accepted')
    # Attach the suffix evidence to writer 1, not the terminal tool.
    lines.insert(lines.index(next(s for s in lines if s.startswith('strata serve: prompt 30 '))), lines.pop())
    for i in range(7):
        cached = 240000 if i else 0
        rows.append(dict(n=240384+i, cached=cached, out=4, native=dict(prompt_n=240384+i-cached,
                         predicted_n=4, cache_n=cached, draft_n=3, draft_n_accepted=2)))
        lines.append(f'strata serve: prompt {240384+i} tokens = {cached} reused + {240384+i-cached} read in '
                     '5 ms (123.0 tok/s), 4 generated in 10 ms (400.0 tok/s), drafts accepted 2 of 3, 1 checkpoints')
    return '\n'.join(lines)+'\n', rows


def marker(text, before, serial):
    key = f'strata serve: prompt {before} '
    return text.replace(key, f'deep256 cta256: launch {serial} 100 10\n'+key)


class EngineEvidence(unittest.TestCase):
    def test_only_successful_candidate_launches_on_both_workloads_count(self):
        control, rows = native_panel()
        self.assertEqual(audit.native(control, rows, False)['dispatch']['samples'], 0)
        short = marker(control, 29, 1)
        both = marker(short, 240385, 33)
        result = audit.native(both, rows, True)
        self.assertEqual(result['dispatch']['short']['n512'], 100)
        self.assertEqual(result['dispatch']['long']['n8192'], 10)
        for text, candidate in ((both, False), (control, True), (marker(short, 240384, 33), True),
                                (marker(marker(control, 28, 1), 240385, 33), True),
                                (both.replace('33 100 10', '33 100 0'), True),
                                (both.replace('33 100', '65 100'), True),
                                (both+'deep256 cta256: error readback\n', True)):
            with self.assertRaises(Invalid):
                audit.dispatch(text, candidate)

    def test_native_cache_and_acceptance_must_match_stream(self):
        control, rows = native_panel()
        for altered in (control.replace('240000 reused + 385', '239999 reused + 386'),
                        control.replace('accepted 2 of 3', 'accepted 1 of 3'),
                        control.replace('190 Q8_0', '189 Q8_0')):
            with self.assertRaises(Invalid):
                audit.native(altered, rows, False)

    def test_no_trial_on_controls_or_environment_override(self):
        run = Path('/private/public-89-12345678')
        stock = dict(exe='/stock', extra_env={})
        trial = engine.trial(stock, run)
        original = engine.down.PINS['helpfix']
        candidate = 'a'*64
        plan = dict(cfg=stock, track=engine.TRACK, issue=89, binary=original, run=str(run),
                    spec=dict(trial_binary=candidate), inputs={'/stock': dict(sha=original), trial['exe']: dict(sha=candidate)})
        with patch.object(engine.build, 'PIN') as pin:
            pin.read_text.return_value = candidate
            self.assertEqual(engine.arm_digest(plan, 'B2', trial), candidate)
            self.assertEqual(engine.arm_digest(plan, 'A1', stock), original)
            for name, cfg in (('A2', trial), ('B1', stock), ('B3', trial), ('B1', dict(trial, extra_env={'X': '1'}))):
                with self.assertRaises(Invalid):
                    engine.arm_digest(plan, name, cfg)

    def test_witness_alone_still_blocks_second_reservation(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            grant = dict(run=directory, issue=89, track=engine.TRACK, boot='same', at=guard.clock())
            ticket = Ticket(run, 'same', grant, engine.build)
            with self.assertRaises(Invalid):
                ticket.reserve(87, guard.STREAM, 'b'*64)
            start = ticket.reserve(89, engine.TRACK, 'a'*64)
            self.assertEqual(start['seconds']-guard.RESERVE, 600)
            ticket.path.unlink()
            with self.assertRaises(Invalid):
                Ticket(run, 'same', grant, engine.build)

    def test_long_tickets_require_full_coverage_before_fallback(self):
        proof = dict(before=collectors(1), after=collectors(3), start=10, end=790)
        class Evidence:
            def sealed(self, name):
                return proof
        with self.assertRaises(Invalid):
            iso.verify_pollers(Evidence(), '', 11, 789, track=guard.STREAM)
        for track in (engine.TRACK, guard.REVISION):
            with self.subTest(track=track):
                proof['end'] = 790
                iso.verify_pollers(Evidence(), '', 11, 789, track=track)
                proof['end'] = 910
                with self.assertRaises(Invalid):
                    iso.verify_pollers(Evidence(), '', 11, 789, track=track)
