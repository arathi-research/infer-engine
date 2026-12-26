from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import deep256_campaign_guard as guard
import deep256_campaign_policy as policy
from deep256_panel import Invalid
import run_deep256_decision_replay as replay
import test_deep256_campaign_pairs as pairs
import test_deep256_campaign_policy as recipes
from test_deep256_campaign_exposure import _suffix
from test_deep256_campaign_placement import panel
from test_deep256_replay_routes import line


def route_sweep():
    """Three synthetic cycles: every 0..96 miss count, then weighted two-miss layers."""
    for i in range(120):
        if i <= 96:
            entries = [(e, 1, int(e >= i)) for e in range(96)]
        else:
            entries = [(e, 12, int(e not in (0, 7))) for e in range(8)]
        yield line(i % 40, 12, entries)


def _put(path, value):
    if isinstance(value, bytes):
        data = value
    elif isinstance(value, list):
        data = ''.join(json.dumps(r) + '\n' for r in value).encode()
    else:
        data = json.dumps(value).encode()
    path.write_bytes(data)
    path.chmod(0o400 if path.suffix not in ('.log', '.jsonl') else 0o600)
    return hashlib.sha256(data).hexdigest()


class DecisionReplay(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def cli(self, *args, status=0):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = replay.main(list(args))
            except SystemExit as exc:
                code = exc.code
        self.assertEqual(code, status, err.getvalue())
        self.assertNotIn(str(self.root), out.getvalue() + err.getvalue())
        self.assertNotIn('private-marker', out.getvalue() + err.getvalue())
        if status:
            self.assertEqual(out.getvalue(), '')
            self.assertNotIn('Traceback', err.getvalue())
        return out.getvalue()

    def test_synthetic_sweep_conserves_groups_and_weighted_entries(self):
        path = self.root/'private-marker.dump'
        digest = _put(path, ''.join(route_sweep()).encode())
        args = ('routes', str(path), '--source', 'synthetic', '--sha256', digest, '--windows', '3')
        raw = self.cli(*args)
        self.assertEqual(raw, self.cli(*args))
        output = json.loads(raw)
        self.assertEqual((output['source'], output['planned_only'], output['measured']), ('synthetic', True, False))
        self.assertEqual(set(map(int, output['miss_histogram'])), set(range(97)))
        for name, groups, entries in [('cpu_only', 0, 0), ('fraction', 644, 644), ('fraction_min1', 672, 925)]:
            p = output['policies'][name]
            self.assertEqual((p['distinct']['pcie'], p['entries']['pcie']), (groups, entries))
            self.assertEqual((p['distinct']['cpu'], p['entries']['cpu']), (4702 - groups, 5208 - entries))
            self.assertEqual(sum(p['entries'].values()), 120 * 12 * 8)
        self.cli(*args[:-1], '4', status=1)  # losing a complete cycle must also be detected
        self.cli(*args, '--execute', status=2)

    def test_missing_digest_links_bad_encoding_and_unsealed_inputs_fail_closed(self):
        path = self.root/'private-marker.dump'
        args = ('routes', str(path), '--windows', '1', '--source', 'native')
        self.cli(*args, status=2)
        for raw in (b'private-marker\xff\n', b'0' * 1201 + b'\n', b'private-marker\n'):
            path.unlink(missing_ok=True)
            digest = _put(path, raw)
            self.cli(*args, '--sha256', digest, status=1)
        path.unlink()
        digest = _put(path, ''.join(list(route_sweep())[:40]).encode())
        self.cli(*args, '--sha256', '0'*64, status=1)
        other = path.rename(self.root/'input')
        path.symlink_to(other)
        self.cli(*args, '--sha256', digest, status=1)
        path.unlink()
        other.rename(path)
        path.chmod(0o600)
        self.cli(*args, '--sha256', digest, status=1)

    def _archive(self):
        fixture, roster = recipes.Plan(), pairs.PairsTest()
        fixture.setUp()
        roster.setUp()
        run, directory = self.root/'public-9-1234abcd', self.root/'public-campaign-abcdefgh'
        work = run/'comparison'
        for path in (run, directory, work):
            path.mkdir(mode=0o700)
        track = 'expert-placement'
        spec = policy.prepare(fixture.stock, run, track)
        parent = dict(event='finish', track='draft-costs', restored=True, boot='private-marker', at=1)
        spec['parent'] = _put(directory/'draft-costs.jsonl', [dict(event='reserve'), parent])
        bindings = roster.manifest
        for i, b in enumerate(bindings):
            b.update(n=28+i, request=guard.digest(['request', i]), render=guard.digest(['render', i]))
        plan = dict(run=str(run), campaign=str(directory), issue=9, track=track, binary='b'*64,
                    spec=spec, cfg=fixture.stock, trial=fixture.stock, cases=bindings, profile='SOLO',
                    seed=173, argv=spec['command'], stock_argv=spec['command'])
        _put(run/'plan.json', plan)
        start = dict(event='reserve', track=track, issue=9, boot='private-marker', plan=guard.digest(plan),
                     prev=guard.digest(parent), at=2)
        finish = dict(event='finish', track=track, issue=9, boot=start['boot'], prev=guard.digest(start),
                      outcome='rejected', restored=True)
        journal = _put(directory/(track+'.jsonl'), [start, finish])
        paging = dict(warning=True, violations=[])
        _put(work/'paging.json', paging)
        receipts = []
        for label in ('A1', 'B1'):
            arm = work/label
            arm.mkdir(mode=0o700)
            owner = dict(invocation=label)
            release = [dict(stopped=1, owner=owner)] + [dict(count=i, drained=True, gpu=[], sockets=[],
                       unit=dict(ActiveState='inactive', ControlGroup=''), paging=dict(violations=[]),
                       memory=dict(mem_available_bytes=53 << 30)) for i in range(1, 11)]
            lines, rows = panel(label == 'B1')
            for i, row in enumerate(rows):
                b = bindings[i]
                row.update(name='tool' if i == 23 else b['name'], request=b['request'], prompt=b['render'],
                           answer='a'*64, thought=0, finish='tool_calls' if i == 23 else 'stop')
                row['native'].update(draft_n=3, draft_n_accepted=0)
                if 0 < i < 23:
                    row.update(primary=True, verified=True, code='pass', holdout=roster.panels['S1']['cases'][i-1]['holdout'])
            first_writer = next(i for i, s in enumerate(lines) if 'prompt 29 tokens' in s)
            lines.insert(first_writer + 1, _suffix(1, 0, 1))
            lines = [s.split('; 100 more')[0].replace('90 hits / 100 lookups', '1440 hits / 1600 lookups') for s in lines]
            saved = dict(warm=rows[0], cases=rows[1:-1], tool=rows[-1])
            actual = dict(sha256=plan['binary'], cmd=spec['command'],
                          env={'STRATA_ROUTE_TAIL_SKIP': '0', **spec['env'][label]})
            files = {'owner.json': owner, 'release.jsonl': release, 'panel.json': saved,
                     'effective.json': actual, 'end.json': actual, 'safety.json': dict(error=None),
                     'engine.log': ('\n'.join(lines)+'\n').encode(), 'worker.jsonl': [dict(phase='bind')],
                     'resources.jsonl': [dict(sample=1)], 'cases.jsonl': [dict(r, at=i) for i, r in enumerate(rows)]}
            hashes = {k: _put(arm/k, v) for k, v in files.items()}
            result = dict(panel=guard.digest(saved), cases=hashes['cases.jsonl'], safety=files['safety.json'])
            hashes['result.json'] = _put(arm/'result.json', result)
            receipts.append(hashes)
        return run, guard.digest([start, finish, paging, receipts]), journal

    def test_rejected_window_has_counts_but_not_layer_replay_or_a_promotion(self):
        run, receipt, journal = self._archive()
        args = ('campaign', str(run), '--evidence-sha256', receipt, '--journal-sha256', journal)
        result = json.loads(self.cli(*args))
        self.assertFalse(result['deployment'] or result['layer_routes_available'])
        self.assertEqual(result['original_outcome'], 'rejected')
        self.assertEqual(set(result['panels']), {'A1', 'B1'})
        b = result['panels']['B1']
        self.assertEqual((b['verified'], b['verification_rows'], b['nonresident'], b['offloaded']), (22, 110, 3520, 0))
        self.assertNotIn('drafts', result)
        self.cli(*args[:-1], '0'*64, status=1)
        # Even a journal not needed to compute the reported counters is bound.
        (run/'comparison'/'B1'/'resources.jsonl').write_bytes(b'{"sample":2}\n')
        self.cli(*args, status=1)

    def test_changed_predecessor_bytes_with_unchanged_handback_still_rejected(self):
        run, receipt, journal = self._archive()
        path = self.root/'public-campaign-abcdefgh'/'draft-costs.jsonl'
        path.write_bytes(b' ' + path.read_bytes())
        with self.assertRaisesRegex(Invalid, 'predecessor'):
            replay.replay_campaign(run, receipt, journal)

    def test_stale_plan_residue_and_duplicate_keys_never_become_receipts(self):
        run, receipt, journal = self._archive()
        path = run/'comparison'/'A1'/'spec.tmp'
        path.touch()
        with self.assertRaisesRegex(Invalid, 'residue'):
            replay.replay_campaign(run, receipt, journal)
        path.unlink()
        plan = run/'plan.json'
        data = json.loads(plan.read_bytes())
        plan.unlink()
        _put(plan, dict(data, issue=9, binary='f'*64))
        with self.assertRaisesRegex(Invalid, 'unbound'):
            replay.replay_campaign(run, receipt, journal)
        plan.unlink()
        _put(plan, b'{"issue":9,"issue":9}')
        with self.assertRaisesRegex(Invalid, 'duplicate'):
            replay.replay_campaign(run, receipt, journal)
