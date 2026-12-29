"""Synthetic frozen receipts only; no worker, tokenizer or grader."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_lazy_sources as sources
from deep256_panel import Invalid, digest
import deep256_prefix_repairs as workload
import deep256_productivity as prod


class FrozenSources(unittest.TestCase):
    def test_hash_covers_bytes_not_decoded_object(self):
        raw = b'{"epoch":"epoch43"}\n'
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sources._SHA256, prefix_plan=sha256(raw).hexdigest()):
            plan = Path(tmp)/'plan.json'
            plan.write_bytes(raw.rstrip())
            with self.assertRaisesRegex(Invalid, 'frozen source drift'):
                sources.load(Path(tmp), Path(tmp))

    def test_prefill_evidence_requires_the_stock_command_and_unique_cap(self):
        argv = ['engine', '--serve', '--prefill', 'auto']
        command = b'launch: engine --serve --prefill auto\n'
        cap = b'strata serve: prompt chunk auto: 32768 tokens\n'
        sources._native(command + cap, argv)
        for raw in (command, command + cap + cap, command + cap.replace(b'32768', b'4096'),
                    command.rstrip() + b' --prefix-pin 1\n' + cap):
            with self.assertRaises(Invalid):
                sources._native(raw, argv)

    def setUp(self):
        self.tasks = [SimpleNamespace(name='sample')]
        writer = dict(role='writer', prompt=digest('first'), answer=digest('one'), end='stop', cap=768,
                      n=300, out=30, cached=0, seconds=2.)
        retry = dict(writer, role='retry', prompt=digest('second'), answer=digest('two'), n=350, cached=175)
        checks = [dict(ok=False, reason='mismatch', seconds=.25), dict(ok=True, reason='', seconds=.25)]
        self.row = dict(name='sample', mode='direct', calls=[writer, retry], checks=checks, seconds=5.)
        self.hidden = {'sample': [dict(answer=writer['answer'], ok=True), dict(answer=retry['answer'], ok=False)]}
        rows = [self.row]
        self.group = dict(rows=rows, signature=workload._signature(rows), summary=prod.summary(rows))

    def test_grade_binding_is_by_attempt_not_just_task(self):
        sources._group(self.group, self.tasks, self.hidden)
        self.hidden['sample'].reverse()
        with self.assertRaisesRegex(Invalid, 'unbound hidden'):
            sources._group(self.group, self.tasks, self.hidden)
        self.hidden['sample'].pop()
        with self.assertRaisesRegex(Invalid, 'incomplete'):
            sources._group(self.group, self.tasks, self.hidden)

    def test_rejects_retry_substitution_truncation_and_illegal_retry(self):
        for change in (dict(role='writer'), dict(end='length', out=768), dict(cached=351)):
            row = deepcopy(self.row)
            row['calls'][1].update(change)
            with self.assertRaises(Invalid):
                sources._row(row, self.hidden['sample'])
        self.row['checks'][0].update(ok=True, reason='')
        with self.assertRaises(Invalid):
            sources._row(self.row, self.hidden['sample'])

    def test_rejects_stale_counts_or_reassigned_primary_verdict(self):
        summary = self.group['summary']
        with self.assertRaisesRegex(Invalid, 'summary'):
            sources._group(dict(self.group, summary=dict(summary, tokens=65)), self.tasks, self.hidden)
        self.row['checks'][-1].update(ok=False, reason='mismatch')
        self.group['summary'] = prod.summary([self.row])
        with self.assertRaisesRegex(Invalid, 'signature'):
            sources._group(self.group, self.tasks, self.hidden)


if __name__ == '__main__':
    unittest.main()
