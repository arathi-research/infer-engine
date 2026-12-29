import json
from pathlib import Path
import tempfile
import unittest

import deep256_campaign_guard as guard
import deep256_dual_build as admission
from deep256_isolation import handoff
from deep256_matrix_shapes import write
from deep256_panel import Invalid


class EvidenceTests(unittest.TestCase):
    def test_incomplete_overrun_and_wrong_outcome_do_not_reconcile(self):
        grant = dict(issue=137, track=guard.HARD, boot='private', at=12)
        plan = dict(run='one')
        start = dict(event='reserve', issue=137, track=guard.HARD, at=13, boot='private', seconds=900,
                     prev=guard.digest(grant), plan=guard.digest(plan))
        finish = dict(event='finish', issue=137, track=guard.HARD, at=913, boot='private', elapsed=900,
                      outcome='completed', restored=True, prev=guard.digest(start))
        for change in ({}, {'outcome': 'rejected'}, {'at': 914, 'elapsed': 901}, {'restored': False},
                       {'track': guard.REVISION}, {'prev': '0'*64}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                write(root/(guard.HARD+'.json'), json.dumps(start).encode())
                path = root/(guard.HARD+'.jsonl')
                path.write_text(json.dumps(start)+'\n'+json.dumps(dict(finish, **change))+'\n')
                path.chmod(0o600)
                evidence = handoff._Evidence(root)
                if change:
                    with self.assertRaises(Invalid):
                        admission.reservation(evidence, plan, grant, outcome='completed')
                else:
                    self.assertEqual(admission.reservation(evidence, plan, grant, outcome='completed'), (start, finish))
                    with self.assertRaises(Invalid):
                        admission.reservation(evidence, dict(run='two'), grant, outcome='completed')

    def test_unknown_run_can_never_request_a_larger_ticket(self):
        from types import SimpleNamespace
        from deep256_engine_ticket import ticket
        with self.assertRaises(Invalid):
            ticket(Path('/private/public-113-12345678'), SimpleNamespace(ISSUE=113, TRACK=guard.HARD))
        self.assertEqual(guard.limit(guard.REVISION)-guard.RESERVE, 600)
        self.assertEqual(guard.limit(guard.HARD)-guard.RESERVE, 720)


class HistoricalSource(unittest.TestCase):
    def test_only_the_terminal_journal_and_complete_frozen_plan_authorize_prior_source(self):
        import deep256_campaign_down as down

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root/'driver.py'
            journal = root/(guard.ARENA+'.jsonl')
            journal.write_bytes(b'{}\n{}\n')
            journal.chmod(0o600)
            plan = dict(run=str(root), track=guard.ARENA, inputs={str(path): dict(sha='a'*64)})
            expected = guard.digest(plan), down._digest(journal)
            path.write_bytes(b'a later checkout')
            names = ('driver.py',)
            self.assertEqual(admission._archived_sources(plan, names, root, expected=expected),
                             {'driver.py': 'a'*64})
            with self.assertRaises(Invalid):
                admission._archived_sources(dict(plan, inputs={}), names, root, expected=expected)
            journal.write_bytes(b'{}\n')
            with self.assertRaises(Invalid):
                admission._archived_sources(plan, names, root, expected=expected)
