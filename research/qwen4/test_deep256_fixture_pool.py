"""CPU-only checks using the production tokenizer and temporary, private campaign files."""
import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import deep256_fixture_pool as pool
import deep256_panel as p


class FixturePoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = p.fixtures()
        samples = {}
        for job in pool.JOBS:
            samples.update(pool._rows(cls.f, job))
        cls.campaign = dict(fixtures=cls.f.digest, seed=p.panel.SEED)
        cls.mid = hashlib.sha256(json.dumps(cls.campaign, sort_keys=True).encode()).hexdigest()
        cls.data = dict(schema=1, manifest=cls.mid, fixtures=cls.f.digest, context=p.CONTEXT,
                        seed=p.panel.SEED, counts=cls.f.counts, samples=samples)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name).resolve()
        (self.run/'configs').mkdir()
        manifest = self.run/'manifest.json'
        manifest.write_text(json.dumps(self.campaign))
        os.link(manifest, self.run/'configs'/(self.mid+'.json'))
        self.path = self.run/'cpu-fixtures'/(self.mid+'.json')
        self.fresh = copy.copy(self.f)
        self.fresh.counts = {}
        self.receipt = copy.deepcopy(self.data)

    def publish(self):
        self.receipt['digest'] = p.digest(self.receipt)
        pool._publish(self.path, self.receipt)

    def test_round_trip_exact_rendered_keys_and_no_model_history(self):
        self.publish()
        pool.load_into(self.fresh, self.run)
        # Independent native measurement must resolve to the already populated cache.
        for name, body in [('cold-260096-0', self.f.needle(260096, 'cold-260096-0')[0]),
                           ('profile-240000', self.f.code(240000, 'profile-240000')),
                           ('tune-seed', self.f.code(240000, 'tune-seed', checkpoint=True)),
                           ('warm-seed', self.f.needle(128000, 'warm-needle', checkpoint=True)[0]),
                           ('short-read', p._body(p.panel.TOOL_MESSAGES, p.panel.CAP, tools=True))]:
            rendered = self.f.render(body)
            key = hashlib.sha256(rendered.encode()).hexdigest()
            self.assertEqual(self.fresh.counts[key], len(self.f.tok.encode(rendered, parse_special=True)), name)
        names = self.receipt['samples'].keys()
        self.assertTrue({f'cold-128000-{i}' for i in range(6)} <= names)
        self.assertTrue({'grow-40000', 'prefix-sibling-6', 'prefix-opt-out', 'decode-probe'} <= names)
        self.assertFalse({'grow-80000', 'grow-tool', 'warm-needle', 'tune-0', 'short-price'} & names)
        self.assertNotIn(p.CODE, self.path.read_text())

    def test_no_overwrite(self):
        self.publish()
        with self.assertRaises(FileExistsError):
            pool._publish(self.path, {})
        self.assertEqual(pool.load_into(self.fresh, self.run), self.receipt['digest'])

    def test_fixture_drift(self):
        self.publish()
        self.fresh.digest = '0'*64
        with self.assertRaises(p.Invalid):
            pool.load_into(self.fresh, self.run)
        self.assertEqual(self.fresh.counts, {})

    def test_campaign_swap_even_with_identical_fixtures(self):
        self.receipt['manifest'] = '0'*64
        self.publish()
        with self.assertRaises(p.Invalid):
            pool.load_into(self.fresh, self.run)

    def test_truncated_coverage(self):
        del self.receipt['samples']['cold-128000-5']
        self.publish()
        with self.assertRaises(p.Invalid):
            pool.load_into(self.fresh, self.run)
        self.assertEqual(self.fresh.counts, {})

    def test_unknown_rendered_hash(self):
        self.receipt['counts']['0'*64] = 128
        self.publish()
        with self.assertRaises(p.Invalid):
            pool.load_into(self.fresh, self.run)

    def test_checksum_protects_even_plausible_counts(self):
        self.receipt['digest'] = p.digest(self.receipt)
        row = self.receipt['samples']['code-0']
        row['prompt_tokens'] += 1
        self.receipt['counts'][row['prompt_sha256']] += 1
        pool._publish(self.path, self.receipt)
        with self.assertRaises(p.Invalid):
            pool.load_into(self.fresh, self.run)

    def test_count_conflict_is_transactional(self):
        self.publish()
        row = self.receipt['samples']['code-0']
        self.fresh.counts[row['prompt_sha256']] = row['prompt_tokens']-1
        before = self.fresh.counts.copy()
        with self.assertRaises(p.Invalid):
            pool.load_into(self.fresh, self.run)
        self.assertEqual(self.fresh.counts, before)

    def bad_size(self, name, n):
        row = self.receipt['samples'][name]
        row['prompt_tokens'] = n
        self.receipt['counts'][row['prompt_sha256']] = n
        self.publish()
        with self.assertRaises(p.Invalid):
            pool.load_into(self.fresh, self.run)
        self.assertEqual(self.fresh.counts, {})

    def test_target_tolerance(self):
        self.bad_size('cold-32768-0', 32768-129)

    def test_generation_overflow_without_target(self):
        self.bad_size('decode-probe', p.CONTEXT-16384+1)

    def test_boolean_is_not_a_count(self):
        self.bad_size('code-0', True)


if __name__ == '__main__':
    unittest.main()
