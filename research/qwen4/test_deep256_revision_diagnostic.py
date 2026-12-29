import copy
from pathlib import Path
import unittest

import deep256_campaign_guard as guard
import deep256_revision_diagnostic as diagnostic
from deep256_panel import Invalid


def owner(name, invocation):
    return dict(unit=name, group='/user.slice/' + name, inode=7, invocation=invocation * 32)


def collectors():
    return dict(before={name: owner(name, 'a') for name in diagnostic.isolation.POLLERS},
                after={name: owner(name, 'b') for name in diagnostic.isolation.POLLERS}, resumed=30)


def counters(at, inbound=0, outbound=0, oom=0):
    return dict(boot='boot', end_ns=at * 1_000_000_000, pswpin=20 + inbound,
                pswpout=30 + outbound, oom_kill=1 + oom)


def paging_row():
    paging = diagnostic.handoff.paging
    return dict(baseline=counters(100), last=counters(160, inbound=2),
                policy_id=paging.POLICY_ID, policy_digest=paging.POLICY_DIGEST,
                max_gap_ns=diagnostic.handoff.GAP, violations=[], page_size=4096,
                samples=60, max_elapsed_ns=1_000_000_000, warning_intervals=1,
                peak_window_bytes=8192, peak_interval_bytes=8192, warning=True,
                swap_in_pages=2, swap_out_pages=0)


class DiagnosticTest(unittest.TestCase):
    def test_collector_generations_without_boot(self):
        receipt = collectors()
        diagnostic._pollers(receipt, 29)
        changed = copy.deepcopy(receipt)
        name = diagnostic.isolation.POLLERS[0]
        changed['after'][name]['invocation'] = changed['before'][name]['invocation']
        with self.assertRaises(Invalid):
            diagnostic._pollers(changed, 29)
        changed = copy.deepcopy(receipt)
        changed['after'][name]['group'] = '/different/' + name
        with self.assertRaises(Invalid):
            diagnostic._pollers(changed, 29)
        with self.assertRaises(Invalid):
            diagnostic._pollers(receipt, 31)
        changed = copy.deepcopy(receipt)
        changed['start'] = 1
        with self.assertRaises(Invalid):
            diagnostic._pollers(changed, 29)

    def test_only_restored_rejected_exact_reservation(self):
        run = Path('/synthetic')
        plan = dict(run=str(run))
        plan_hash = guard.digest(plan)
        grant = dict(boot='boot', at=1)
        start = dict(event='reserve', issue=113, track=guard.REVISION, boot='boot', at=2,
                     prev=guard.digest(grant), seconds=780, plan=plan_hash)
        finish = dict(event='finish', issue=113, track=guard.REVISION, boot='boot', at=3,
                      prev=guard.digest(start), elapsed=1, outcome='rejected', restored=True)
        kwargs = dict(run=run, journal='a' * 64, recorded_journal='a' * 64,
                      plan_sha256=plan_hash, witness=start)
        self.assertEqual(diagnostic._reservation(plan, grant, start, finish, **kwargs), 1)
        for change in (dict(outcome='completed'), dict(outcome='unsafe'), dict(restored=False),
                       dict(prev='b' * 64), dict(elapsed=2)):
            with self.subTest(change=change), self.assertRaises(Invalid):
                diagnostic._reservation(plan, grant, start, {**finish, **change}, **kwargs)
        with self.assertRaises(Invalid):
            diagnostic._reservation(plan, grant, start, finish, **{**kwargs, 'recorded_journal': 'b' * 64})
        with self.assertRaises(Invalid):
            diagnostic._reservation(plan, grant, start, finish, **{**kwargs, 'plan_sha256': 'b' * 64})

    def test_clean_and_unsafe_paging_are_not_diagnostics(self):
        row = paging_row()
        clean = dict(row, last=counters(160), warning=False, warning_intervals=0,
                     peak_window_bytes=0, peak_interval_bytes=0, swap_in_pages=0)
        for changed in (clean, dict(row, swap_out_pages=1), dict(row, violations=['unsafe']),
                        dict(row, warning_intervals=0), dict(row, last=counters(160, inbound=2, oom=1))):
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                diagnostic.handoff._Host(changed, 'boot', 60, clean=False)

    def test_ordered_late_sample_does_not_relax_unsafe_counters(self):
        host = diagnostic.handoff._Host(paging_row(), 'boot', 60, clean=False)
        # Stock release remains on the strict path, before the warning.
        host.sample(counters(110))
        strict = diagnostic.handoff._Host(paging_row(), 'boot', 60, clean=False)
        strict.sample(counters(110))
        with self.assertRaises(RuntimeError):
            strict.sample(counters(111, inbound=1))
        samples = diagnostic._DiagnosticSamples(host)
        samples.sample(counters(111, inbound=1))
        for row in (counters(112), counters(112, inbound=1, outbound=1),
                    counters(112, inbound=1, oom=1), counters(160, inbound=2),
                    counters(110, inbound=1)):
            with self.subTest(row=row), self.assertRaises(RuntimeError):
                samples.sample(row)

    def test_invalid_identity_rejected_before_access(self):
        with self.assertRaises(Invalid):
            diagnostic.diagnostic(Path('/synthetic'), journal_sha256='bad', plan_sha256='a' * 64)


if __name__ == '__main__':
    unittest.main()
