from pathlib import Path
import unittest

import deep256_campaign_guard as guard
import deep256_scale_provenance as provenance


class ScaleProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.terminal = dict(boot='boot', at=100, outcome='unsafe', restored=False)
        self.before = dict(boot='boot', unit='worker.service', group='/slice/worker.service',
                           invocation='1'*32, inode=10)
        self.router = dict(unit='router.service', group='/slice/router.service', invocation='2'*32, inode=11)
        self.owner = dict(self.before, invocation='3'*32, inode=12)
        self.receipt = dict(event='operational-return', plan=provenance.PLAN, journal=provenance.JOURNAL,
                            terminal_sha256='b'*64, owner=self.owner, router=self.router,
                            original_lane_sha256='a'*64, observed=101, timing_admissible=False,
                            original_outcome='unsafe', services=7, deployment=False)

    def operational(self, receipt):
        return provenance._operational(receipt, self.terminal, self.before, self.router)

    def test_return_requires_fresh_worker_and_resumed_router(self):
        self.assertEqual(self.operational(self.receipt), self.owner)
        for change in (dict(owner=self.before), dict(owner=dict(self.owner, boot='other')),
                       dict(owner=dict(self.owner, group='/other/worker.service')),
                       dict(router=dict(self.router, invocation='4'*32)), dict(observed=100)):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.operational(dict(self.receipt, **change))

    def test_cannot_promote_or_rebind_operational_proof(self):
        for change in (dict(timing_admissible=True), dict(deployment=0), dict(original_outcome='completed'),
                       dict(terminal_sha256='0'*63), dict(original_lane_sha256='A'*64),
                       dict(plan='0'*64), dict(journal='0'*64)):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.operational(dict(self.receipt, **change))

    def test_stopped_audit_rejects_promotion_and_short_schedule(self):
        shapes = [dict(n=512, copies=8, triplets=36, graph_calls=13824),
                  dict(n=8192, copies=1, triplets=36, graph_calls=13824)]
        result = dict(outcome='blocked', handback_verified=False, parity=True, timing_admissible=False,
                      evidence_sha256=provenance.STOPPED, journal_sha256=provenance.JOURNAL,
                      plan_sha256=provenance.PLAN, shapes=shapes)
        provenance._stopped(result)
        for change in (dict(handback_verified=True), dict(hypothetical_winner='stock'),
                       dict(shapes=[dict(shapes[0], triplets=35), shapes[1]])):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                provenance._stopped(dict(result, **change))

    def test_ticket_rejects_noncanonical_or_outside_run(self):
        root = Path('/synthetic/root')
        for run in ('/synthetic/root/./public-80-12345678', '/synthetic/other/public-80-12345678',
                    '/synthetic/root/public-84-12345678'):
            with self.subTest(run=run), self.assertRaises(RuntimeError):
                provenance._original_run(root, dict(run=run, issue=80, track=guard.SCALE))
