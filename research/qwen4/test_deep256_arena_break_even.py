import unittest

from deep256_arena_break_even import _compare
from deep256_panel import digest


def _bracket():
    def row(name, *, writer=False, solved=False):
        saved = dict(name=name, request=digest(['request', name]), prompt=digest(['render', name]),
                     finish='tool_calls' if name == 'tool' else 'stop', answer=digest(['answer', name]),
                     n=24, out=8, cached=0, thought=0, native={})
        if writer:
            saved.update(primary=solved, verified=solved, holdout=None,
                         code='pass' if solved else 'format')
            saved['native'].update(draft_n=4, draft_n_accepted=2)
        return saved

    arms, audits = {}, {}
    for label, startup, panel, tool in (('A1', 9.5, 20, 2), ('B1', 17.5, 18, 5),
                                        ('B2', 19.5, 17, 3), ('A2', 11.5, 21, 3)):
        arena = label.startswith('B')
        arms[label] = dict(warm=dict(row('warm'), reply_s=.5), tool=row('tool'), tool_s=tool,
                           wall_s=panel, cases=[row(f'writer-{i}', writer=True, solved=i != 0) for i in range(22)])
        native = dict(expert_slots=90, backing_bytes=32 if arena else 24, backing_bytes_rounded=True,
                      backing='arena' if arena else 'complement', fully_pinned=True, prefill_share='on',
                      pcie_refinement_observed=True, matched=True, hits=54, lookups=60, offloaded=0,
                      offered=88, accepted=44, suffix_offered=50, writer_offered=88,
                      writer_accepted=44, writer_suffix_offered=50)
        audits[label] = dict(startup_s=startup, native=native,
                             resources=dict(samples=8, gpu_free_mib=2000, available_bytes=10 << 30,
                                            peak_bytes=(40 if arena else 33) << 30))
    return arms, audits


class ArenaBreakEvenTest(unittest.TestCase):
    def test_strict_four_repeat_gate_and_tool_charged_once_per_batch(self):
        arms, audits = _bracket()
        report = _compare(arms, audits, timed=True)
        self.assertTrue(report['timed'])
        self.assertFalse(report['screen'])
        crossings = report['crossings']
        self.assertEqual({(b, a): crossing['first_strictly_cheaper_repeat']
                          for b, comparisons in crossings.items() for a, crossing in comparisons.items()},
                         {('B1', 'A1'): 5, ('B1', 'A2'): 3, ('B2', 'A1'): 4, ('B2', 'A2'): 3})
        batches = crossings['B1']['A1']['batches']
        self.assertEqual([(b['repeats'], b['candidate_minus_control_s']) for b in batches],
                         [(1, 6), (4, 0), (16, -24), (64, -120), (256, -504)])
        self.assertEqual((batches[1]['control_s'], batches[1]['candidate_s'], batches[1]['verified']), (90, 90, 84))
        self.assertEqual(batches[1]['candidate_verified_per_hour'], 3360)
        self.assertEqual(report['arms']['B1']['phases'],
                         dict(startup_s=17.5, warm_reply_s=.5, writer_wall_s=13, terminal_tool_s=5,
                              once_s=18, repeat_s=18))
        audits['B1']['startup_s'] -= .5
        report = _compare(arms, audits, timed=True)
        self.assertTrue(report['screen'])
        self.assertEqual(report['crossings']['B1']['A1']['first_strictly_cheaper_repeat'], 4)

    def test_first_cheaper_repeat_can_be_unsampled_absent_or_temporary(self):
        arms, audits = _bracket()
        audits['B1']['startup_s'] = 265.5
        arms['B1']['wall_s'] = 19
        crossing = _compare(arms, audits, timed=True)['crossings']['B1']['A1']
        self.assertEqual(crossing['first_strictly_cheaper_repeat'], 257)
        self.assertFalse(crossing['batches'][-1]['candidate_cheaper'])
        arms['B1']['wall_s'] = 20
        crossing = _compare(arms, audits, timed=True)['crossings']['B1']['A1']
        self.assertIsNone(crossing['first_strictly_cheaper_repeat'])
        self.assertEqual(crossing['batches'][-1]['candidate_minus_control_s'], 256)
        audits['B1']['startup_s'] = .5
        arms['B1']['wall_s'] = 22
        crossing = _compare(arms, audits, timed=True)['crossings']['B1']['A1']
        self.assertEqual(crossing['first_strictly_cheaper_repeat'], 1)
        self.assertEqual([b['candidate_cheaper'] for b in crossing['batches']], [True, True, False, False, False])

    def test_rejected_handback_keeps_drift_but_does_not_read_durations(self):
        arms, audits = _bracket()
        for label, saved in arms.items():
            del audits[label]['startup_s'], saved['warm']['reply_s']
            saved.update(tool_s=None, wall_s=None)
        arms['B1']['cases'][0].update(answer=digest('other answer'), n=27, out=10)
        arms['B1']['cases'][0]['native']['draft_n'] += 2
        for key in ('offered', 'writer_offered'):
            audits['B1']['native'][key] += 2
        report = _compare(arms, audits, timed=False)
        self.assertFalse(report['screen'])
        self.assertFalse(report['timed'])
        self.assertTrue(all('phases' not in arm for arm in report['arms'].values()))
        crossing = report['crossings']['B1']['A1']
        self.assertNotIn('batches', crossing)
        self.assertEqual(crossing['parity']['answer_changes'], 1)
        self.assertEqual(crossing['parity']['draft_changes'], 1)
        delta = crossing['candidate_minus_control']
        self.assertEqual(delta['tokens']['writers'], dict(input=3, output=2, cached=0, reasoning=0))
        self.assertEqual(delta['draft_exposure']['writer_offered'], 2)
        self.assertEqual(delta['placement']['backing_bytes'], 8)
        self.assertEqual(delta['resources']['peak_bytes'], 7 << 30)

    def test_native_suffix_drift_with_the_same_per_request_drafts_is_not_timed(self):
        arms, audits = _bracket()
        audits['B1']['native'].update(suffix_offered=48, writer_suffix_offered=48)
        report = _compare(arms, audits, timed=True)
        self.assertFalse(report['screen'])
        for control in ('A1', 'A2'):
            crossing = report['crossings']['B1'][control]
            self.assertTrue(crossing['parity']['matched'])
            self.assertFalse(crossing['exposure_matched'])
            self.assertNotIn('batches', crossing)
            self.assertTrue(report['crossings']['B2'][control]['timed'])
        self.assertNotIn('phases', report['arms']['B1'])

    def test_same_total_solves_cannot_hide_a_lost_task_or_tool_change(self):
        arms, audits = _bracket()
        arms['B2']['cases'][0].update(verified=True, primary=True, code='pass')
        arms['B2']['cases'][1].update(verified=False, primary=False, code='format')
        arms['B2']['tool']['answer'] = digest('other tool call')
        report = _compare(arms, audits, timed=True)
        crossing = report['crossings']['B2']['A1']
        self.assertEqual((crossing['parity']['lost_solves'], crossing['parity']['gained_solves']), (1, 1))
        self.assertEqual(crossing['parity']['answer_changes'], 1)
        self.assertNotIn('batches', crossing)
        self.assertFalse(report['screen'])


if __name__ == '__main__':
    unittest.main()
