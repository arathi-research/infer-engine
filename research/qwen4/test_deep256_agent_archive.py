"""Offline coverage of the three-window 256K recall fixture."""
import re
import unittest

from deep256_agent_archive import archive


TAG = '24d0f9709ca8451a'
MARKER = re.compile(r'^\[(AMBER WINDOW|COBALT WINDOW|JADE WINDOW)\] code: ([0-9a-f]{8})$')


class ArchiveTest(unittest.TestCase):
    def test_three_distinct_windows_at_independent_depths(self):
        prompt, expected = archive(TAG)
        letters = 0
        markers = []
        for line in prompt.splitlines():
            if line.startswith(' '):
                self.assertIsNotNone(re.fullmatch(r'(?: [a-z])+', line))
                self.assertGreater(len(set(line)), 24)
                letters += len(line) // 2
            elif match := MARKER.fullmatch(line):
                markers.append((*match.groups(), letters))

        self.assertEqual(letters, 260800)
        self.assertEqual([name for name, _, _ in markers], ['AMBER WINDOW', 'COBALT WINDOW', 'JADE WINDOW'])
        for (_, _, at), depth in zip(markers, (0.05, 0.50, 0.95)):
            self.assertAlmostEqual(at / letters, depth, delta=0.005)
        keys = [key for _, key, _ in markers]
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(expected, ' '.join(keys))

    def test_answer_is_local_to_its_archive_and_only_in_marker_lines(self):
        prompt, expected = archive(TAG)
        self.assertEqual((prompt, expected), archive(TAG))
        other_prompt, other_expected = archive('24d0f9709ca8451b')
        for text, answer, foreign in ((prompt, expected, other_expected), (other_prompt, other_expected, expected)):
            self.assertNotIn(answer, text)
            self.assertEqual(re.findall(r'\b[0-9a-f]{8}\b', text), answer.split())
            for key in foreign.split():
                self.assertNotIn(key, text)
        self.assertNotIn(TAG, prompt)

    def test_malformed_tags_are_rejected(self):
        for tag in ('', TAG[:-1], TAG + '0', TAG.upper(), TAG[:-1] + 'g', TAG + '\n', TAG[:-1] + '０',
                    TAG.encode('ascii'), None, 123):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                archive(tag)


if __name__ == '__main__':
    unittest.main()
