import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import deep256_campaign_guard as guard
import deep256_campaign_routing as routing
from deep256_panel import Invalid


class RoutingInputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.run = self.root/'public-27-1234abcd'
        self.prior = self.root/'public-18-1234abcd'
        for folder in (self.run, self.prior):
            folder.mkdir(mode=0o700)

    @staticmethod
    def seal(path, row):
        data = json.dumps(row).encode()
        path.write_bytes(data)
        path.chmod(0o400)
        return hashlib.sha256(data).hexdigest()

    def test_journal_requires_exact_bytes_and_complete_terminal_boundary(self):
        path = self.run/'cases.jsonl'
        raw = b'{"event":"retry","policy":"A2"}\n'
        path.write_bytes(raw)
        path.chmod(0o600)
        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual(routing._journal(path, digest), [{'event': 'retry', 'policy': 'A2'}])
        path.write_bytes(raw.replace(b'A2', b'A1'))
        with self.assertRaisesRegex(Invalid, 'changed writer journal'):
            routing._journal(path, digest)
        path.write_bytes(raw[:-1])
        with self.assertRaisesRegex(Invalid, 'incomplete'):
            routing._journal(path, hashlib.sha256(raw[:-1]).hexdigest())

    def test_a_resealed_registry_cannot_substitute_an_earlier_control(self):
        rows = [dict(track=track, issue=i, pr=i+100, head=f'{i+100:040x}', code=f'{i:040x}',
                     evidence=f'{i:064x}', run=f'public-{i}-1234abcd')
                for i, track in enumerate(routing.combined.SINGLES, 3)]
        for row in rows:
            (self.root/row['run']).mkdir(mode=0o700)
        attempts = ['effort', 'cpu-overlap']
        report = dict(issue=18, track='combined', measured=False, deployment=False, attempts=attempts,
                      singles={r['track']: dict(r, profile='SOLO') for r in rows if r['track'] in attempts})
        evidence = self.seal(self.prior/'offline.json', report)
        files = {k: str(i)*64 for i, k in enumerate(('writer1', 'A1', 'B', 'A2'))}
        anchor = guard.digest([evidence, files])
        self.seal(self.run/'sources.json', dict(issue=18, run=self.prior.name, evidence=evidence, files=files))
        rows[4]['head'] = 'f'*40
        self.seal(self.prior/'sources.json', rows)
        with self.assertRaisesRegex(Invalid, 'different serving evidence'):
            routing._index(self.run, self.root, anchor)
        files['A2'] = files['A1']
        with self.assertRaisesRegex(Invalid, 'unmatched routing inputs'):
            routing._index(self.run, self.root, guard.digest([evidence, files]))
        self.seal(self.run/'offline.json', report)
        with self.assertRaisesRegex(Invalid, 'already used'):
            routing._index(self.run, self.root, anchor)
