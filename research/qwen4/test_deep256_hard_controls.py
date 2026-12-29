import json
from pathlib import Path
import unittest

import deep256_hard_controls as hard
import deep256_panel as p
import deep256_repair_power as power
import deep256_revision_budget as budget


class HardControls(unittest.TestCase):
    def test_bad_rosters_cannot_displace_a_new_task(self):
        panels = {domain: module.PROBLEMS for domain, module in hard._PANELS.items()}
        old = next(iter(power._PANELS.values()))[0].PROBLEMS[0]
        for first in (panels['settlement'][0], panels['dispatch'][1], old):
            with self.subTest(first=first[0]), self.assertRaises(p.Invalid):
                hard._build(dict(panels, dispatch=(first, *panels['dispatch'][1:])))
        with self.assertRaises(p.Invalid):
            hard._build(dict(reversed(list(panels.items()))))

    def test_snapshot_contains_fault_not_solution_or_private_checks(self):
        for domain, group in hard.suites().items():
            rendered = budget.body(group, group[0].primary.task, 'full')['messages']
            text = '\n'.join(message['content'] for message in rendered)
            for record in group:
                base = record.primary
                with self.subTest(domain=domain, task=base.task.name):
                    self.assertIn(base.broken.strip(), text)
                    for code in (base.gold, record.near_miss):
                        self.assertNotIn(code.strip(), text)
                    inputs = [p._json(f.cases)['inputs'] for f in (base, record.holdout)]
                    self.assertFalse(any(args in inputs[0] for args in inputs[1]))
                    for fixture in (base, record.holdout):
                        self.assertNotIn(fixture.outputs_sha256, text)
                        self.assertNotIn(json.dumps(p._json(fixture.cases)['inputs']), text)
        with self.assertRaises(p.Invalid):
            hard.manifest(Path(hard.__file__).parent.parent)
