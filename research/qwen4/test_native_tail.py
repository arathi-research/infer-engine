"""A historical first control is evidence, not permission to start it again."""
from pathlib import Path
import unittest

import deep256_campaign_guard as guard
import native_parity_result as parity
import native_tail_plan as ticket
import native_worker as worker


class ResumeTests(unittest.TestCase):
    def test_tail_rejects_repeated_control_at_both_command_boundaries(self):
        root = Path('/private/window')
        with self.assertRaisesRegex(RuntimeError, 'repeat'):
            ticket.command(root, {}, 'A1')
        for arm, slots, expected in (('A1', '4096', False), ('B1', '8192', True),
                                     ('B2', '8192', True), ('A2', '4096', True), ('A2', '8192', False)):
            folder = root/'comparison'/arm
            command = ['--pack', '/pack', '--native', '/model', '--ple-gguf', '/ple', '--context', '262144',
                       '--workers', '13', '--expert-slots', slots, '--requests-file',
                       str(root/f'requests-{arm[0]}.json'), '--guarded', '--session-cache-mib', '512',
                       '--session-gdn', 'host', '--session-first', '--session-probe']
            with self.subTest(arm=arm, slots=slots):
                self.assertIs(worker._bound_session_command(folder, root/'infer-engine', command,
                                                           track=ticket.TRACK), expected)

    def test_a_tail_cannot_substitute_for_a_historical_panel_or_skip_a_repeat(self):
        def evidence(track, arms):
            records = [dict(arm=arm, seals={'output': arm}) for arm in arms]
            return parity.trust(dict(track=track, diagnostic={}), records)['arms']

        self.assertEqual(list(evidence(ticket.TRACK, ('B1', 'B2', 'A2'))), ['B1', 'B2', 'A2'])
        for arms in (('A1',), ('B2',), ('B1', 'A2'), ('B1', 'B1'), ('B1', 'B2', 'A2', 'A1')):
            with self.subTest(arms=arms), self.assertRaisesRegex(RuntimeError, 'inventory'):
                evidence(ticket.TRACK, arms)
        with self.assertRaisesRegex(RuntimeError, 'inventory'):
            evidence(guard.NATIVE_RELEASE, ('B1', 'B2', 'A2'))


if __name__ == '__main__':
    unittest.main()
