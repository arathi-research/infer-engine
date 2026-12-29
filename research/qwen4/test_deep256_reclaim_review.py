from pathlib import Path
import unittest

import deep256_campaign_guard as guard
from deep256_panel import Invalid
import deep256_reclaim_review as review


class StoppedBracket(unittest.TestCase):
    def test_only_a_complete_owner_bound_restored_stop_can_supply_counts(self):
        grant = dict(issue=167, track=guard.PROJECT, boot='private', seconds=900, at=12)
        plan = dict(run=str(Path('/unavailable')))
        start = dict(event='reserve', issue=167, track=guard.PROJECT, at=13, boot='private', seconds=900,
                     prev=guard.digest(grant), plan=guard.digest(plan))
        finish = dict(event='finish', issue=167, track=guard.PROJECT, at=913, boot='private', elapsed=900,
                      outcome='unsafe', restored=True, prev=guard.digest(start))
        review._unsafe(grant, plan, start, finish, start)
        for change in ({'outcome': 'completed'}, {'restored': False}, {'prev': '0'*64},
                       {'at': 914, 'elapsed': 901}, {'boot': 'foreign'}, {'track': guard.ARENA}):
            with self.subTest(change=change), self.assertRaises(Invalid):
                review._unsafe(grant, plan, start, dict(finish, **change), start)
        with self.assertRaises(Invalid):
            review._unsafe(grant, dict(run='another'), start, finish, start)
        with self.assertRaises(Invalid):
            review._unsafe(grant, plan, start, finish, dict(start, seconds=1000))
