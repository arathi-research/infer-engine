"""Portable policy tests. No host checks, CUDA, or generated-code execution."""
from copy import deepcopy
import unittest

import deep256_panel as p
import deep256_productivity as prod
import deep256_repairs as repairs
import deep256_retry as retry


def run_task(mode, first_ok=False, retry_ok=True):
    task = repairs.Task('subtree-deltas', 'Public contract')
    prompts = []

    def request(role, prompt, cap):
        prompts.append((role, prompt))
        answer = {'writer': 'initial', 'reviewer': 'advice', 'retry': 'revision'}[role]
        return answer, dict(role=role, prompt=p.digest(prompt), answer=p.digest(answer), end='stop',
                            cap=cap, n=240159, out=9, cached=240006, seconds=.4)

    def grade(task, text):
        # Advice is never a solution; only the writer's submissions can be graded.
        ok = {'initial': first_ok, 'revision': retry_ok}[text]
        return dict(ok=ok, reason='' if ok else repairs.MISMATCH)

    result = prod.repair(task, mode, request, grade, feedback=None if mode=='direct' else retry.feedback)
    return result, prompts


def batch(mode):
    rows = [run_task(mode, first_ok=bool(i))[0] for i in range(16)]
    for i, row in enumerate(rows):
        row['name'] = str(i)
    return dict(mode=mode, rows=rows)


class Routing(unittest.TestCase):
    def test_passes_do_not_pay_for_review(self):
        row, prompts = run_task('rescue', first_ok=True)
        self.assertEqual(prompts, [('writer','Public contract')])
        self.assertEqual(prod.summary([row])['reviewer_s'], 0)

    def test_review_only_after_failure_and_bounded(self):
        row, prompts = run_task('rescue', retry_ok=False)
        self.assertEqual([role for role,_ in prompts], ['writer','reviewer','retry'])
        self.assertIn('initial', prompts[1][1])
        self.assertIn('unchanged counters', prompts[1][1])
        self.assertIn('advice', prompts[2][1])
        report = prod.summary([row])
        self.assertEqual((report['solved'], report['retries'], report['reviewer_s']), (0,1,.4))

    def test_targeted_retry_without_review(self):
        row, prompts = run_task('targeted')
        self.assertEqual([role for role,_ in prompts], ['writer','retry'])
        self.assertIn('unchanged counters', prompts[1][1])
        self.assertEqual(prod.summary([row])['solved'], 1)
        direct = run_task('direct')[1]
        self.assertEqual(direct[0], prompts[0])
        self.assertIn(repairs.MISMATCH, direct[1][1])
        self.assertNotIn('unchanged counters', direct[1][1])

    def test_diagnostics_do_not_forward_untrusted_errors(self):
        task = repairs.Task('subtree-deltas', 'contract')
        with self.assertRaises(p.Invalid):
            retry.feedback(task, 'untrusted traceback')
        self.assertIn('No prose', retry.feedback(task, 'Return just one python fenced code block.'))

    def test_rejects_repeated_answer_or_cache_drift(self):
        prefix = [batch(mode) for mode in retry.ORDER[:4]]
        for index, call, key in [(1,0,'answer'), (3,-1,'answer'), (2,-1,'cached')]:
            with self.subTest(index=index, call=call, key=key):
                changed = deepcopy(prefix)
                changed[index]['rows'][0]['calls'][call][key] = 239000 if key=='cached' else 'changed'
                with self.assertRaises(p.Invalid):
                    retry.validate(changed)
        with self.assertRaises(p.Invalid):
            retry.decide(prefix)
