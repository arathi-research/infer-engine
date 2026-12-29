"""Synthetic responses through the real request and receipt path; no service or sandbox."""
from collections import deque
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign as c
from deep256_panel import Invalid, digest
import deep256_repair_power as power
import deep256_repairs as repairs
import deep256_revision_budget as revision
import deep256_revision_panel as panel

_PASS = ('', True)
_FORMAT = 'Return just one python fenced code block.'
_RAW = 'synthetic untrusted answer'
_HIDDEN = 'synthetic independent failure detail'


def _script(label, verdicts):
    groups = tuple(power.suites().values())
    full = ('full', ('eager_retry',))
    paths = ((full, ('short', ('fresh_full', 'feedback_full', 'feedback_short'))) if label == 'S1' else
             (('short', ('feedback_short', 'feedback_full', 'fresh_full')), full))

    def reply(task, role, reason):
        text = f'{_RAW} {task.name} {role}'
        return text if reason == _FORMAT else f'```python\ndef {task.name}():\n    return {text!r}\n```'

    yield c.off('Reply with exactly OK.', 32), 'OK', ()
    for group in groups if label == 'S1' else groups[::-1]:
        for record in group if label == 'S1' else group[::-1]:
            task = record.primary.task
            for role, retries in paths:
                reason, hidden = verdicts.get((task.name, role), _PASS)
                first = reply(task, role, reason)
                yield revision.body(group, task, role), first, ((record.primary, reason), (record.holdout, hidden))
                if reason:
                    for retry in retries:
                        if retry == 'fresh_full':
                            body = revision.body(group, task, 'full')
                        else:
                            route = 'revise_short' if retry == 'feedback_short' else 'revise_full'
                            body = revision.body(group, task, route, first, reason)
                        why, extra = verdicts.get((task.name, retry), _PASS)
                        yield body, reply(task, retry, why), ((record.primary, why), (record.holdout, extra))
    yield c.tool_body(), '', ()


class _Synthetic:
    def __init__(self, label, verdicts):
        self.label = label
        self.ticks = self.sent = self.checked = 0
        self.script = _script(label, verdicts)
        self.pending = deque()
        self.emitted = []
        self.bindings = panel.manifest(self)
        self.cases = c.manifest(self)

    def time(self):
        return self.ticks / 1024

    def measure(self, body):
        self.ticks += 3
        return digest(['synthetic render', body]), 1 + len(json.dumps(body['messages'])) // 8

    def chat(self, body, *, check):
        check()
        if self.pending:
            raise AssertionError('another request before both grading checks')
        expected, text, judges = next(self.script)
        if body != expected:
            raise AssertionError('wrong body, task, feedback, or request order')
        self.sent += 1
        self.pending.extend((fixture, verdict, text) for fixture, verdict in judges)
        _, n = self.measure(body)
        self.ticks += 16 + n
        tool = 'tools' in body
        timings = dict(prompt_n=n, predicted_n=2, cache_n=0, prompt_ms=2, predicted_ms=4)
        if judges:
            timings.update(draft_n=3, draft_n_accepted=1)
        return dict(model=c.Profile.SOLO.model, prompt_tokens=n, cached_tokens=0, completion_tokens=2,
                    usage=dict(prompt_tokens=n, completion_tokens=2, total_tokens=n+2,
                               completion_tokens_details={'reasoning_tokens': 0}),
                    timings=timings, reasoning='', finish='tool_calls' if tool else 'stop', content=text,
                    tool_name='read_file' if tool else '', tool_args='{"path":"policy.txt"}' if tool else '',
                    call_id='synthetic call' if tool else '', ttft_s=2/1024,
                    visible_ttft_s=None if tool else 3/1024, wall_s=(19+n)/1024)

    def grade(self, fixture, text):
        expected, verdict, source = self.pending.popleft()
        if fixture is not expected or text != source:
            raise AssertionError('wrong independent fixture or submission')
        self.checked += 1
        if type(verdict) is bool:
            self.ticks += 11
            return dict(ok=verdict, reason='' if verdict else _HIDDEN)
        self.ticks += 7
        return dict(ok=not verdict, reason=verdict)

    def emit(self, row):
        self.ticks += 5
        self.emitted.append(row)

    def run(self, budget=lambda: 200):
        with patch.object(panel, 'now', self.time), patch.object(panel.mtp, 'now', self.time), \
             patch.object(panel.audit, 'check', self.grade):
            saved = panel.measure(self.chat, budget, self.emit, None, None, fixtures=self,
                                  bindings=self.bindings, label=self.label, cases=self.cases)
        if self.pending or next(self.script, None) is not None or saved['rows'] != self.emitted:
            raise AssertionError('collection omitted a required request, grader, or receipt')
        return saved


def synthetic_arm(label, verdicts=None):
    """Return (saved, bindings, cases); verdict overrides map (name, role) to (reason, holdout_ok)."""
    run = _Synthetic(label, {} if verdicts is None else verdicts)
    return run.run(), run.bindings, run.cases


class PanelTests(unittest.TestCase):
    def test_mirrored_collection_charges_both_checks_and_never_uses_hidden_feedback(self):
        names = [record.primary.task.name for group in power.suites().values() for record in group]
        reasons = (_FORMAT, repairs.MISMATCH, *repairs.FAILURES.values())
        verdicts = {(name, 'full' if i % 2 else 'short'): (why, i % 2 == 0)
                    for i, (name, why) in enumerate(zip(names, reasons))}
        verdicts[names[0], 'full'] = (repairs.MISMATCH, False)
        verdicts[names[0], 'feedback_full'] = (repairs.FAILURES['syntax'], False)
        verdicts[names[-1], 'short'] = ('', False)
        for label in ('S1', 'S2'):
            with self.subTest(label=label):
                saved, _, _ = synthetic_arm(label, verdicts)
                warm, *graded, tool = panel.rows(saved)
                self.assertEqual((warm['name'], tool['name']), ('warm', 'tool'))
                self.assertEqual(saved['wall_s'], sum(r['verdict_s'] + 5/1024 for r in graded))
                by_role = {(r['name'], r['role']): r for r in graded}
                self.assertEqual({role for (name, role) in by_role if name == names[-1]}, {'short', 'full'})
                for (name, role), row in by_role.items():
                    why, extra = verdicts.get((name, role), _PASS)
                    self.assertEqual((row['reason'], row['primary'], row['holdout'], row['verified']),
                                     (why, not why, extra, not why and extra))
                    dynamic = role in ('eager_retry', 'feedback_full', 'feedback_short')
                    self.assertEqual(row['verdict_s'], row['reply_s'] + (21 + 3*dynamic)/1024)
                    first = 'full' if role == 'eager_retry' else 'short'
                    self.assertEqual(row['prior'], by_role[name, first]['answer'] if dynamic else None)
                    if role == 'fresh_full':
                        self.assertEqual(row['request'], by_role[name, 'full']['request'])
                        self.assertEqual(row['prompt'], by_role[name, 'full']['prompt'])
                packed = json.dumps(saved)
                for private in (_RAW, _HIDDEN, 'synthetic call', 'policy.txt'):
                    self.assertNotIn(private, packed)

    def test_manifest_binds_count_boundary_and_rejects_non_numeric_counts(self):
        cap = c.Profile.SOLO.context - c.CAP
        frozen = panel.manifest(SimpleNamespace(measure=lambda _: ('f'*64, cap)))
        self.assertEqual(frozen['fulfillment'][0]['full']['n'], cap)
        for n in (False, True, 0, cap + 1):
            with self.subTest(n=n), self.assertRaisesRegex(Invalid, 'revision request binding'):
                panel.manifest(SimpleNamespace(measure=lambda _: ('f'*64, n)))

    def test_reordered_tasks_are_rejected_before_warm(self):
        run = _Synthetic('S1', {})
        entries = run.bindings['fulfillment']
        entries[0], entries[1] = entries[1], entries[0]
        with self.assertRaisesRegex(Invalid, 'revision task order'):
            run.run()
        self.assertEqual(run.sent, 0)

    def test_pristine_request_and_render_are_both_frozen(self):
        for field, failure in (('request', 'writer input drift'), ('render', 'prompt identity')):
            with self.subTest(field=field):
                run = _Synthetic('S1', {})
                run.bindings['fulfillment'][0]['full'][field] = 'f'*64
                with self.assertRaisesRegex(Invalid, failure):
                    run.run()
                self.assertEqual(run.sent, 1 + (field == 'render'))
                self.assertEqual(run.checked, 0)

    def test_strict_budget_boundary_reserves_both_checks_before_writer(self):
        run = _Synthetic('S1', {})
        budget = iter([200]*3 + [panel.WRITER_S + 2*c.CHECK_SECONDS]).__next__
        with self.assertRaisesRegex(Invalid, 'insufficient request and grading time'):
            run.run(budget)
        self.assertEqual(run.sent, 1)
        self.assertEqual(run.checked, 0)

    def test_no_partial_grade_if_independent_check_loses_reserve(self):
        run = _Synthetic('S2', {})
        with self.assertRaisesRegex(Invalid, 'late independent grader admission'):
            run.run(lambda: c.CHECK_SECONDS if run.checked else 200)
        self.assertEqual(run.sent, 2)
        self.assertEqual(run.checked, 1)
        self.assertEqual([r['name'] for r in run.emitted], ['warm'])


if __name__ == '__main__':
    unittest.main()
