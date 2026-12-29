import copy
import unittest

import deep256_draft_divergence as divergence
from deep256_panel import Invalid


def bracket():
    def row(i):
        return dict(name=str(i), request=str(i), prompt=str(i), n=10, out=5, cached=0,
                    thought=0, finish='stop', answer='a', primary=True, holdout=True,
                    verified=True, code='pass', native=dict(prompt_n=10, predicted_n=5,
                    cache_n=0, draft_n=3, draft_n_accepted=2))
    saved = dict(warm=row(0), cases=[row(i) for i in range(1, 23)], tool=row(23),
                 tool_s=1, wall_s=2)
    arms = {label: copy.deepcopy(saved) for label in divergence._ORDER}
    audits = {label: dict(suffix_by_request=[0] * 24) for label in divergence._ORDER}
    return arms, audits


class DivergenceTest(unittest.TestCase):
    def test_exact_and_changes_are_paired(self):
        arms, audits = bracket()
        self.assertTrue(divergence._bracket(arms, audits)['exact'])
        for label in ('B1', 'B2'):
            row = arms[label]['cases'][2]
            row['native']['draft_n'] = 4
            row['answer'] = 'b'
            row['verified'] = False
            audits[label]['suffix_by_request'][3] = 1
        result = divergence._bracket(arms, audits)
        self.assertFalse(result['exact'])
        self.assertEqual(result['stable_losses'], 1)
        self.assertEqual(result['crossings']['A1_B1']['first_writer']['offers'], 3)
        self.assertEqual(result['crossings']['A1_B1']['changed']['suffix'], 1)
        self.assertTrue(result['within']['full']['exact'])

    def test_ambiguity_and_missing_exposure(self):
        arms, audits = bracket()
        arms['B1']['cases'][0]['verified'] = False
        native = arms['A1']['cases'][1]['native']
        del native['draft_n'], native['draft_n_accepted']
        result = divergence._bracket(arms, audits)
        self.assertEqual(result['ambiguous_solves'], 1)
        self.assertEqual(result['crossings']['A1_B1']['missing_exposure'], 1)
        self.assertFalse(result['exact'])

    def test_invalid_identity_reconciliation_and_audit(self):
        arms, audits = bracket()
        arms['B1']['cases'][0]['request'] = 'different'
        with self.assertRaises(Invalid):
            divergence._bracket(arms, audits)
        arms, audits = bracket()
        arms['B1']['cases'][0]['native']['predicted_n'] = 4
        with self.assertRaises(Invalid):
            divergence._bracket(arms, audits)
        arms, audits = bracket()
        audits['B1']['suffix_by_request'][1] = True
        with self.assertRaises(Invalid):
            divergence._bracket(arms, audits)


if __name__ == '__main__':
    unittest.main()
