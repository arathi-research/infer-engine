#!/usr/bin/env python3
"""Offline checks for explicit, fail-closed qualification inputs."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class EvidenceConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = patch.dict(os.environ, {'INFER_DATA_DIR': self.tmp.name}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        path = Path(__file__).with_name('quality_sglang_evidence.py')
        spec = importlib.util.spec_from_file_location('evidence_test', path)
        self.evidence = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.evidence)

    def test_missing_private_configuration_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'INFER_SGLANG_EVIDENCE_BUNDLE'):
            self.evidence.configure_evidence()
        with self.assertRaisesRegex(ValueError, 'INFER_SGLANG_EVIDENCE_PINS'):
            self.evidence.evidence_pins_path()

    def test_matching_operator_hash_does_not_authorize_incomplete_anchors(self):
        bundle = {'final': 'final', 'comparison': 'comparison', 'q2': 'q2', 'failed': 'failed',
                  'anchors': {self.evidence.HISTORICAL: '0' * 64}}
        data = json.dumps(bundle).encode()
        path = Path(self.tmp.name) / 'bundle.json'
        path.write_bytes(data)
        os.environ['INFER_SGLANG_EVIDENCE_BUNDLE'] = str(path)
        os.environ['INFER_SGLANG_EVIDENCE_BUNDLE_SHA256'] = hashlib.sha256(data).hexdigest()
        with self.assertRaisesRegex(ValueError, 'anchor inventory changed'):
            self.evidence.configure_evidence()


if __name__ == '__main__':
    unittest.main()
