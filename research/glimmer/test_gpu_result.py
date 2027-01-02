import unittest

from gpu_result import CONTROLS, PROFILES, compare, markdown


def _context(width, window):
    n = window * 95 // 100
    lanes, events = [], []
    for i in range(width):
        lane = dict(id_slot=i, window=window, solved=True, reuse_ok=True)
        for turn, name in enumerate(('retrieval', 'follow_up')):
            count, reused = (n, 0) if not turn else (n+40, n+8)
            lane[name] = dict(prompt_sha256=f'{turn}:{i}', prompt_tokens=count, completion_tokens=8,
                              reused_tokens=reused, processed_tokens=count-reused, grade='solved',
                              exact_by_position=[True]*3, truncated=False)
            events.append(dict(slot=i, prompt=count, initial=reused, evaluated=count-reused, generated=8,
                               launch_s=turn*6+i*.1, release_s=turn*6+5, truncated=False))
        lanes.append(lane)
    return dict(solved=True, lanes=lanes, wave_wall_s=[5, .15], safety=dict(gpu_free_min_mib=1875),
                events=dict(complete=True, peak_active=width, tasks=sorted(events, key=lambda x: x['launch_s'])))


def _arm(width, seconds):
    wave = dict(ok=True, worker_passes=4, workers=[dict(ok=True) for _ in range(4)], clients=width,
                handoff_fidelity=True, coordinator=dict(ok=True), wall_s=seconds, verified_task_wall_s=seconds)
    return dict(wave=wave, events=dict(complete=True, peak_active=width, tasks=[{}]*10,
                                      totals=dict(initial=312, prompt=624)),
                panel=dict(useful=2*width, draft_n=10, draft_n_accepted=4, tokens_per_second=25.2),
                safety=dict(gpu_free_min_mib=1875))


class Decision(unittest.TestCase):
    def setUp(self):
        self.arms = {name: _arm(1, t) for name, t in zip(CONTROLS, (10, 11))}
        self.ctx = {}
        for name, width, window, _ in PROFILES:
            self.arms[name] = _arm(width, 8)
            self.ctx[name] = _context(width, window)
        self.paging = dict(violations=[], warning=False, swap_in_pages=0, swap_out_pages=0)

    def verdict(self, restored=True):
        return compare(self.arms, self.ctx, self.paging, restored=restored)

    def test_exact_faster_flank_only_and_no_performance_promotion(self):
        result = self.verdict()
        self.assertAlmostEqual(result['control_drift'], .1)
        for profile in result['candidates'].values():
            self.assertTrue(profile['merits_repeat'])
            self.assertEqual(profile['gain'], .25)
        self.assertFalse(result['deployment'])
        report = markdown(result, self.arms, self.ctx)
        self.assertIn('24/24 facts', report)
        self.assertIn('50.0%', report)
        self.assertIn('+25.00% verified OMP throughput', report)
        self.arms['duo']['wave'].update(wall_s=9.4, verified_task_wall_s=9.4)
        self.assertFalse(self.verdict()['candidates']['duo']['merits_repeat'])

    def test_missed_merge_page_in_or_unverified_return_never_earns_a_ranking(self):
        for key in ('swap_in_pages', 'swap_out_pages'):
            self.paging[key] = 1
            self.assertIsNone(self.verdict()['candidates']['solo']['gain'])
            self.paging[key] = 0
        self.assertFalse(self.verdict(False)['comparable_controls'])
        self.arms[CONTROLS[1]]['wave']['handoff_fidelity'] = False
        self.assertFalse(self.verdict()['comparable_controls'])

    def test_independent_inputs_matching_reuse_and_both_lifetime_intersections_required(self):
        self.ctx['duo']['events']['tasks'][2]['release_s'] = 6.05
        self.ctx['quad']['lanes'][3]['retrieval']['prompt_sha256'] = '0:0'
        self.ctx['solo']['events']['tasks'][1]['initial'] = 0
        for profile in self.verdict()['candidates'].values():
            self.assertFalse(profile['full_context'])
            self.assertFalse(profile['merits_repeat'])

    def test_missing_control_or_occupancy_is_not_inferred_from_omp_client_width(self):
        self.arms['solo'] = dict(unsupported=True)
        self.arms['duo']['events']['complete'] = False
        self.arms['quad']['events']['peak_active'] = 3
        self.arms[CONTROLS[0]]['wave']['workers'][0]['diagnostic'] = 'sensitive response text'
        self.ctx.clear()
        result = self.verdict()
        for profile in result['candidates'].values():
            self.assertIsNone(profile['gain'])
        report = markdown(result, self.arms, self.ctx)
        self.assertNotIn('sensitive', report)
        self.assertNotIn('verified OMP throughput', report)
        self.assertIn('no complete long probe', report)
