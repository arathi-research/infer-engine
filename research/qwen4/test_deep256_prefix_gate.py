import json
import unittest

import deep256_panel as p
import deep256_prefix_gate as gate
import deep256_prefix_tail as tail


def arm(ttft=1., cached=16384):
    names = ['prefix-seed', *(f'prefix-sibling-{i}' for i in range(1, 7)), 'prefix-opt-out',
             'branch-a', 'branch-b', 'resume-a', 'changed-repo']
    samples, fingerprints = [], {}
    for name in names:
        sibling = name.startswith('prefix-sibling-')
        samples.append(dict(name=name, correct=True, prompt_sha256=p.digest(name), budget=64,
                            prompt_tokens=33792, completion_tokens=12, cached_tokens=cached if sibling else 0,
                            ttft_s=ttft if sibling else 1., wall_s=4.))
        fingerprints[name] = {k: p.digest([name, k]) for k in
                              ('content', 'reasoning', 'tool_name', 'tool_args', 'finish', 'semantic')}
    repairs = dict(signature=p.digest('repairs'), summary=dict(solved=6, tasks=16, verified_per_hour=72.))
    return dict(samples=samples, fingerprints=fingerprints, repairs=repairs, safety_ok=True)


class PrefixTail(unittest.TestCase):
    def test_only_declared_snapshot_is_shortened_not_prompt_or_private_turn(self):
        for count in (1, 2):
            messages = [p.message('system', 'rules'), p._user('public')]
            messages[count-1]['content'] = 'é' * 513
            messages.append(p._user('private' * 100))
            request = p._body(messages, 64, checkpoint=True, reuse=True)
            self.assertNotIn('strata_prefix', tail.reserve_tail(request))
            original = dict(request, strata_prefix={'messages': count})
            sent = tail.reserve_tail(original)
            self.assertEqual(sent.pop('strata_prefix'), {'message': count-1, 'chars': 1})
            self.assertEqual(sent, request)
            self.assertEqual(original['strata_prefix'], {'messages': count})

    def test_refuse_opt_out_short_snapshot_and_private_pin(self):
        req = p._body([p.message('system', 's'*513), p._user('x'*600)], 64, checkpoint=True, reuse=True)
        req['strata_prefix'] = {'messages': 1}
        for change in (dict(cache_prompt=False), dict(strata_checkpoint=False),
                       dict(strata_prefix={'messages': 2}), dict(strata_prefix={'messages': True}),
                       dict(messages=[p.message('system', 's'*512), p._user('x')])):
            with self.assertRaises(p.Invalid):
                tail.reserve_tail(dict(req, **change))

    def test_fast_siblings_cannot_mask_slow_or_uncached_repairs(self):
        arms = [arm(), arm(.8, 32768), arm()]
        for i, sample in enumerate(arms):
            sample['repairs']['rows'] = [dict(name=str(j), calls=[
                dict(role='writer', n=5000, cached=4000 if i == 1 and j else 0),
                dict(role='retry', n=5500, cached=4200)]) for j in range(16)]
        self.assertFalse(tail.decide(*arms)['passed'])
        arms[1]['repairs']['summary']['verified_per_hour'] = 80.
        self.assertTrue(tail.decide(*arms)['passed'])
        arms[2]['repairs']['rows'][-1]['calls'][0]['cached'] = 4000
        self.assertFalse(tail.decide(*arms)['passed'])
        arms[2]['repairs']['rows'][-1]['calls'][0]['cached'] = 0
        arms[1]['samples'][9]['correct'] = False
        self.assertFalse(tail.decide(*arms)['passed'])


class PrefixScreen(unittest.TestCase):
    def setUp(self):
        self.left, self.trial, self.right = arm(), arm(.8, 32768), arm()

    def compare(self):
        result = gate.decide(self.left, self.trial, self.right)
        json.dumps(result, allow_nan=False)
        return result

    def reject(self, reason):
        result = self.compare()
        self.assertFalse(result['passed'])
        self.assertIn(reason, ' '.join(result['reasons']))
        return result['metrics']

    def test_paired_screen_not_qualification(self):
        self.right['repairs']['summary']['verified_per_hour'] = 75.
        result = self.compare()
        self.assertTrue(result['passed'], result['reasons'])
        self.assertTrue(result['screening_only'])
        metrics = result['metrics']
        self.assertEqual(metrics['cached_ttft_s']['paired_ci95'], [1.25, 1.25])
        self.assertEqual(metrics['extra_cached_tokens'], [16384]*6)
        self.assertEqual(metrics['verified_per_hour'], [72., 72., 75.])
        self.assertTrue(metrics['resume_ttft_s']['screening_only'])
        self.assertEqual(metrics['resume_ttft_s']['n'], 1)

    def test_even_one_sibling_must_beat_both_controls(self):
        self.right['samples'][6]['cached_tokens'] = 32768
        metrics = self.reject('incremental reuse')
        self.assertEqual(metrics['extra_cached_tokens'][-1], 0)
        self.assertTrue(metrics['cached_ttft_s']['above_noise'])
        self.left['samples'][1]['cached_tokens'] = 16383
        self.reject('insufficient warm')

    def test_cold_negative_controls(self):
        for i in (0, 7):
            with self.subTest(index=i):
                self.trial = arm(.8, 32768)
                self.trial['samples'][i]['cached_tokens'] = 1
                self.reject('not cold')

    def test_gain_must_clear_floor_and_flanking_drift(self):
        self.trial = arm(.995, 32768)
        self.reject('1% floor')
        self.trial = arm(.8, 32768)
        self.right = arm(1.3)
        metric = self.reject('within drift')['cached_ttft_s']
        self.assertGreater(metric['paired_ci95'][0], 1)
        self.assertAlmostEqual(metric['noise'], .3)

    def test_paired_interval_uses_faster_control_for_each_sibling(self):
        # Both controls have median 1, but each ties B on a different pair.
        for i in (1, 2):
            self.left['samples'][i]['ttft_s'] = .8
            self.right['samples'][i+2]['ttft_s'] = .8
        gain = self.reject('paired interval')['cached_ttft_s']
        self.assertTrue(gain['above_noise'])
        self.assertEqual(gain['paired_ci95'][0], 1.)

    def test_resume_uses_faster_control_and_elapsed_time_limit(self):
        self.left['samples'][10]['ttft_s'] = 1.5
        self.trial['samples'][10]['ttft_s'] = 1.03
        self.assertTrue(self.compare()['passed'])
        self.trial['samples'][10]['ttft_s'] = 1.0305
        self.assertAlmostEqual(self.reject('resume-a')['resume_ttft_s']['slowdown'], .0305)

    def test_greedy_and_semantic_divergence_keep_descriptive_metrics(self):
        self.right['fingerprints']['branch-b']['content'] = p.digest('different')
        metrics = self.reject('controls divergent')
        self.assertEqual(metrics['cached_ttft_s']['medians'], [1., .8, 1.])
        self.assertEqual(metrics['solved'], [6, 6, 6])
        self.right = arm()
        self.trial['fingerprints']['changed-repo']['semantic'] = p.digest('stale')
        self.reject('candidate divergent')
        self.trial['samples'][-1]['correct'] = False
        self.reject('incorrect')

    def test_no_swapped_or_shortened_work(self):
        for field, value in (('budget', 63), ('prompt_sha256', p.digest('other')),
                             ('prompt_tokens', 33791), ('completion_tokens', 11)):
            with self.subTest(field=field):
                self.trial = arm(.8, 32768)
                self.trial['samples'][2][field] = value
                self.reject('candidate divergent')
        rows = self.trial['samples']
        rows[1], rows[2] = rows[2], rows[1]
        self.reject('reordered')
        rows.pop()
        self.assertEqual(self.reject('incomplete')['cached_ttft_s']['n'], 6)

    def test_repair_drift_insufficient_solves_and_safety(self):
        self.trial['repairs']['signature'] = 'private-signature'
        self.reject('repair drift')
        self.assertNotIn('private-signature', json.dumps(self.compare()))
        self.trial = arm(.8, 32768)
        self.left['repairs']['summary']['solved'] = 7
        self.reject('repair drift')
        for a in (self.left, self.trial, self.right):
            a['repairs']['summary']['solved'] = 5
        self.reject('fewer than six')
        self.right['safety_ok'] = 1
        self.reject('unsafe: A2')

    def test_missing_and_impossible_evidence_fail_closed(self):
        for key, value in (('wall_s', .1), ('ttft_s', float('nan')), ('ttft_s', 0),
                           ('cached_tokens', 33793), ('cached_tokens', True), ('correct', 1),
                           ('completion_tokens', 65), ('prompt_tokens', p.CONTEXT)):
            with self.subTest(field=key, value=value):
                self.trial = arm(.8, 32768)
                self.trial['samples'][1][key] = value
                self.assertFalse(self.compare()['passed'])
        self.trial = arm(.8, 32768)
        del self.trial['fingerprints']['resume-a']['semantic']
        self.reject('fingerprint')
        self.trial = arm(.8, 32768)
        self.trial['repairs']['summary']['verified_per_hour'] = float('inf')
        self.reject('invalid repair')
        self.trial['repairs']['summary'].update(tasks=15, verified_per_hour=72.)
        self.reject('invalid repair')
        self.trial = None
        self.reject('invalid samples')
