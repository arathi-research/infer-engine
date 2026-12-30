"""Keep the old and new fixed-slot experiments distinct, even with the same executable."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import native_first_plan as first
import native_qualify_inputs as inputs
import native_qualify_plan as ticket
import native_qualify_result as result
import native_session_plan as session
import native_worker as worker
from test_native_qualify_inputs import Fragments, _previous


class QualificationTicket(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root/'public-221-AAAAAAAA'
        self.run.mkdir(mode=0o700)
        ref = Fragments()
        diagnostic = inputs.make_plan(_previous(ref), ref)
        self.enterContext(patch.object(ticket, '_PANEL_SHA', guard.digest(diagnostic)))
        cfg = {'args': ['--pack', '/pack', '--native', '/native', '--ple-gguf', '/ple']}
        bound = {str(self.run/'infer-engine'): {'sha': ticket.BINARY_SHA}}
        for variant, batch in diagnostic['requests'].items():
            path = self.run/f'requests-{variant}.json'
            session.smoke._durable(path, batch)
            bound[str(path)] = {'sha': sha256(path.read_bytes()).hexdigest()}
        self.plan = dict(schema=1, at=100, boot='boot', issue=ticket.ISSUE, track=ticket.TRACK,
                         seconds=ticket.CAP, recovery=guard.RESERVE, minimum_s=session.MINIMUM,
                         arm_s=ticket.ARM_SECONDS, cfg=cfg, run=str(self.run), parent=ticket.PARENT,
                         revision='revision', binary_sha256=ticket.BINARY_SHA, inputs=bound,
                         diagnostic=diagnostic, program='b'*64, argv=session.smoke.worker_args(self.run, cfg))
        self.plan['bindings'] = session._arm_bindings(self.plan)

    def test_old_grant_cannot_be_reused_even_with_a_recomputed_digest(self):
        for change in (dict(issue=first.ISSUE, track=first.TRACK, parent=first.PARENT),
                       dict(parent=first.PARENT), dict(binary_sha256='1'*64), dict(inputs={}),
                       dict(seconds=ticket.CAP + 1), dict(recovery=0)):
            altered = dict(self.plan, **change)
            altered['bindings'] = session._arm_bindings(altered)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                ticket.validate(altered, guard.digest(altered), 110)
        with self.assertRaises(RuntimeError):
            first.command(self.run, self.plan, 'B1')

    def test_rebound_symmetric_substitution_is_not_the_original_panel(self):
        altered = deepcopy(self.plan)
        for batch in altered['diagnostic']['requests'].values():
            batch[7]['cut'] += 8
        altered['bindings'] = session._arm_bindings(altered)
        with self.assertRaisesRegex(RuntimeError, 'matched saved-prefix'):
            ticket.validate(altered, guard.digest(altered), 110)
        altered = deepcopy(self.plan)
        altered['diagnostic']['specs']['B2']['requests'][8]['prompt_ids'][0] += 1
        altered['bindings'] = session._arm_bindings(altered)
        with self.assertRaisesRegex(RuntimeError, 'matched saved-prefix'):
            ticket.command(self.run, altered, 'A1')

    def test_only_the_selected_expert_count_and_matching_request_file_can_run(self):
        ticket.validate(self.plan, guard.digest(self.plan), 110)
        work = self.run/'comparison'
        work.mkdir(mode=0o700)
        window = SimpleNamespace(run=self.run, plan=self.plan, pending_unit=None, work=work)
        for arm, slots in (('A1', '4096'), ('B1', '8192'), ('B2', '8192'), ('A2', '4096')):
            binary, argv, digest = ticket.command(self.run, self.plan, arm)
            self.assertEqual(argv[11:], [slots, '--requests-file', str(self.run/f'requests-{arm[0]}.json'),
                                         '--guarded', '--session-cache-mib', '512', '--session-gdn', 'host',
                                         '--session-first'])
            for change in ('auto', '8192' if slots == '4096' else '4096'):
                with self.assertRaisesRegex(ValueError, 'unbound'):
                    worker._arm_folder(window, binary, [*argv[:11], change, *argv[12:]], digest, 13, arm)
            self.assertEqual(worker._arm_folder(window, binary, argv, digest, 13, arm), work/arm)
            with self.assertRaises(FileExistsError):
                worker._arm_folder(window, binary, argv, digest, 13, arm)

    def test_unsafe_return_or_mismatch_prohibits_grades_and_timing(self):
        records = [dict(arm=arm) for arm in session.native_inputs.ORDER]
        clean = dict(clean=True, observer_warning=False, terminal_swap_in=0)
        for diff, host, expected in ((None, dict(clean, clean=False), 'return_review'),
                                     (None, dict(clean, observer_warning=True), 'return_review'),
                                     (None, dict(clean, terminal_swap_in=1), 'return_review'),
                                     (dict(field='ids'), clean, 'mismatch')):
            captured = dict(records=records if not diff else records[:2], difference=diff)
            proof = dict(ledger='rejected' if diff else 'completed', restored=True, host=host)
            observed = dict(difference=diff, metrics={'arms': {}})
            with self.subTest(host=host, diff=diff), patch.object(result, '_check', return_value=({}, observed)):
                verdict = result.finalize(self.run, self.plan, captured, proof, None)
                self.assertEqual((verdict['outcome'], verdict['coding'], verdict['timing']), (expected, None, False))
                self.assertFalse((self.run/'grading-start.json').exists())


if __name__ == '__main__':
    unittest.main()
