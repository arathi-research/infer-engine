import unittest

import deep256_campaign_prefix as screen
import deep256_panel as p


def arms():
    result = []
    for index in range(3):
        samples, fingerprints = [], {}
        for name in screen.ORDER:
            bound = 0 if name == 'seed' else 30000
            if name == 'edit-head':
                bound = 10000
            if name == 'opt-out':
                bound = 200
            cached = 0 if name in ('seed', 'opt-out') else min(bound, 20000)
            if name in screen.SIBLINGS:
                cached = 28000 if index == 1 else 20000
            pin = 27000 if index == 1 and (name == 'seed' or name in screen.SIBLINGS) else None
            ttft = .8 if index == 1 and name in screen.SIBLINGS else 1.0
            samples.append(dict(name=name, prompt_sha256=p.digest(name), budget=64, prompt_tokens=34000,
                                completion_tokens=5, cached_tokens=cached, ttft_s=ttft, wall_s=2.0,
                                correct=True, pin_tokens=pin, max_reuse=bound))
            fingerprints[name] = {k: p.digest([name, k]) for k in gate_fields()}
        result.append(dict(samples=samples, fingerprints=fingerprints, safety_ok=True, mode='isolation-only'))
    return result


def gate_fields():
    return ('content', 'reasoning', 'tool_name', 'tool_args', 'finish', 'semantic')


def row(arm, name):
    return next(x for x in arm['samples'] if x['name'] == name)


class FakeFixtures:
    def bundle(self, tokens, header, marks, question):
        text = header + ('x' * 2400)
        for _, mark in marks:
            text += mark
        return text + ('y' * 3600) + question


class IsolationDesign(unittest.TestCase):
    def test_schedule_and_scoped_pins(self):
        cases = screen.design(FakeFixtures())
        self.assertEqual(len(cases), 34)
        self.assertEqual(tuple(name for name, _, _ in cases), screen.ORDER)
        sibling_answers = {answer for name, _, answer in cases if name in screen.SIBLINGS}
        self.assertEqual(len(sibling_answers), 6)
        for name, body, _ in cases:
            candidate = screen._request(body, True, name)
            control = screen._request(body, False, name)
            self.assertNotIn('strata_prefix', control)
            if name == 'seed' or name in screen.SIBLINGS:
                self.assertEqual(candidate['strata_prefix'],
                                 {'message': 0, 'chars': len(body['messages'][0]['content']) - 512})
            else:
                self.assertNotIn('strata_prefix', candidate)
        self.assertFalse(cases[-1][1]['cache_prompt'])
        self.assertFalse(cases[-1][1]['strata_checkpoint'])


    def test_warmup_cannot_spend_the_prompts_or_drain_budget(self):
        left = iter((60, 44))
        def chat(body, *, check):
            check()
            self.fail('warmup returned after the reserve was exhausted')
        with self.assertRaisesRegex(p.Invalid, 'consumed later case'):
            screen.measure(chat, lambda: next(left), None, FakeFixtures(), [], False, [1]*34, 3)


class IsolationDecision(unittest.TestCase):
    def test_valid_isolation_not_combination_evidence(self):
        decision = screen.decide(arms())
        self.assertTrue(decision['passed'], decision['reasons'])
        self.assertFalse(decision['eligible'])

    def test_missing_and_reordered_rows(self):
        for mutation in ('missing', 'order'):
            data = arms()
            if mutation == 'missing':
                data[1]['samples'].pop()
            else:
                data[1]['samples'][1:3] = reversed(data[1]['samples'][1:3])
            self.assertFalse(screen.decide(data)['passed'])

    def test_wrong_private_or_shared_marker(self):
        for name in ('private-a-1', 'resume-b-6', 'sibling-2'):
            data = arms()
            data[1]['fingerprints'][name]['content'] = p.digest('incorrect')
            self.assertFalse(screen.decide(data)['passed'])
            data = arms()
            row(data[1], name)['correct'] = False
            self.assertFalse(screen.decide(data)['passed'])

    def test_both_edit_boundaries_and_cache_limits(self):
        for name, value in (('edit-head', 28000), ('edit-tail', 26000)):
            data = arms()
            for arm in data:
                row(arm, name)['max_reuse'] = value
            self.assertFalse(screen.decide(data)['passed'])
        data = arms()
        row(data[1], 'edit-tail')['cached_tokens'] = 30001
        self.assertFalse(screen.decide(data)['passed'])
        data = arms()
        row(data[1], 'opt-out')['cached_tokens'] = 1
        self.assertFalse(screen.decide(data)['passed'])

    def test_reuse_past_previous_assistant_turn_is_not_a_valid_resume(self):
        data = arms()
        row(data[1], 'resume-a-4')['cached_tokens'] = 30001
        self.assertFalse(screen.decide(data)['passed'])

    def test_pin_and_control_direction(self):
        data = arms()
        row(data[1], 'sibling-1')['cached_tokens'] = 20000
        self.assertFalse(screen.decide(data)['passed'])
        data = arms()
        row(data[0], 'seed')['pin_tokens'] = 27000
        self.assertFalse(screen.decide(data)['passed'])
        data = arms()
        row(data[1], 'private-b-1')['pin_tokens'] = 27000
        self.assertFalse(screen.decide(data)['passed'])

    def test_confidence_and_private_regression(self):
        data = arms()
        for name in screen.SIBLINGS:
            row(data[1], name)['ttft_s'] = .97
        self.assertFalse(screen.decide(data)['passed'])
        data = arms()
        for name in screen.SIBLINGS[-2:]:
            row(data[1], name)['ttft_s'] = 1.1
        decision = screen.decide(data)
        self.assertLessEqual(decision['metrics']['cached_ttft_s']['paired_flank_ci95'][0], 1)
        self.assertFalse(decision['passed'])
        data = arms()
        for i in range(1, 7):
            row(data[1], f'resume-b-{i}')['ttft_s'] = 1.04
        self.assertFalse(screen.decide(data)['passed'])

    def test_fingerprints_and_native_counts_required(self):
        data = arms()
        del data[1]['fingerprints']['resume-a-3']
        self.assertFalse(screen.decide(data)['passed'])
        data = arms()
        row(data[1], 'sibling-3')['cached_tokens'] = 34001
        self.assertFalse(screen.decide(data)['passed'])
        self.assertFalse(screen.decide(data[:2])['passed'])


if __name__ == '__main__':
    unittest.main()
