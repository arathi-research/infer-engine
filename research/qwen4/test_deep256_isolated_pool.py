from pathlib import Path
import tempfile
import unittest

import deep256_isolated_pool as study
from deep256_panel import Invalid


class Comparison(unittest.TestCase):
    def test_different_call_plan_weights_or_executable_cannot_enter_replication(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            plan, probe = stage/study.pool.PLAN, stage/study.single.EXE
            manifest = dict(track=study.TRACK, matrices_sha256=study.MATRICES_SHA256,
                            outputs={str(plan): dict(sha256=study.PLAN_SHA256),
                                     str(probe): dict(sha256=study.PROBE_SHA256)})
            for key in ('track', 'matrices_sha256'):
                with self.assertRaises(Invalid):
                    study.comparison(stage, dict(manifest, **{key: 'changed'}))
            for path in (plan, probe):
                changed = dict(manifest['outputs'])
                changed[str(path)] = dict(sha256='0'*64)
                with self.assertRaises(Invalid):
                    study.comparison(stage, dict(manifest, outputs=changed))


if __name__ == '__main__':
    unittest.main()
