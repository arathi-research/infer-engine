import copy
import unittest

from deep256_panel import Invalid
from deep256_revision_evidence import native
from test_deep256_campaign_placement import panel


def fixture():
    lines, original = panel()
    rows = [copy.deepcopy(row) for row in (original[0], original[1], original[1], original[-1])]
    for row in rows:
        row['native'].update(draft_n=3, draft_n_accepted=0)
    # Repeated task names are intentional: different paths revisit the same task.
    log = (['connection refused while worker starts', 'client connected',
            'native dense: STRATA_Q8_INPLACE=1 packed 190 Q8_0 matrices in-place ready'] + lines[:9] +
           lines[9:11] + lines[11:12] +
           ['strata serve: suffix drafts: 1 windows, 0 of 2 drafts accepted'] +
           lines[12:13] + lines[11:13] + lines[-2:])
    return log, rows


class RevisionNativeTest(unittest.TestCase):
    def test_profile_startup_and_variable_repeated_requests(self):
        lines, rows = fixture()
        result = native('\n'.join(lines), rows)
        self.assertEqual(result['expert_slots'], 9400)
        self.assertEqual(result['offered'], 12)
        self.assertEqual(result['accepted'], 0)
        self.assertEqual(result['writer_offered'], 6)
        self.assertEqual(result['writer_suffix_offered'], 2)

    def test_changed_receipt_and_cache_counts_fail(self):
        lines, rows = fixture()
        rows[1]['native']['predicted_n'] += 1
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)
        lines, rows = fixture()
        counter = next(i for i, line in enumerate(lines) if 'decode expert cache hit rate' in line)
        lines[counter] = lines[counter].replace('90 hits', '89 hits')
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)

    def test_optional_suffix_and_draft_receipts(self):
        lines, rows = fixture()
        suffix = next(i for i, line in enumerate(lines) if line.startswith('strata serve: suffix drafts:'))
        self.assertEqual(native('\n'.join(lines), rows)['suffix_offered'], 2)
        lines[suffix] = 'strata serve: suffix drafts: 1 windows, 0 of 4 drafts accepted'
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)
        lines, rows = fixture()
        del rows[-1]['native']['draft_n']
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)

    def test_requires_writer_exposure_not_warm_or_tool(self):
        lines, rows = fixture()
        lines = [line for line in lines if not line.startswith('strata serve: suffix drafts:')]
        first = next(i for i, line in enumerate(lines) if line.startswith('strata serve: prompt '))
        lines.insert(first + 1, 'strata serve: suffix drafts: 1 windows, 0 of 2 drafts accepted')
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)
        lines, rows = fixture()
        prompts = [i for i, line in enumerate(lines) if line.startswith('strata serve: prompt ')]
        lines[prompts[2]] = lines[prompts[2]].replace('accepted 0 of 3', 'accepted 0 of 0')
        rows[2]['native']['draft_n'] = 0
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)
        lines, rows = fixture()
        suffix = next(i for i, line in enumerate(lines) if line.startswith('strata serve: suffix drafts:'))
        lines[suffix] = 'strata serve: suffix drafts: 1 windows, 0 of 3 drafts accepted'
        prompts = [i for i, line in enumerate(lines) if line.startswith('strata serve: prompt ')]
        lines.insert(prompts[2] + 1, 'strata serve: suffix drafts: 1 windows, 0 of 3 drafts accepted')
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)
        lines, rows = fixture()
        lines = [line for line in lines if not line.startswith('native dense:')]
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)

    def test_missing_profile_offload_and_bad_boundaries_fail(self):
        lines, rows = fixture()
        with self.assertRaises(Invalid):
            native('\n'.join(line for line in lines if 'expert cache auto:' not in line), rows)
        counter = next(i for i, line in enumerate(lines) if 'decode expert cache hit rate' in line)
        lines[counter] += '; 100 more read by the GPU over PCIe or from another GPU (50.0% of all 200 routed)'
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)
        lines, rows = fixture()
        rows[-1]['name'] = 'warm'
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows)


if __name__ == '__main__':
    unittest.main()
