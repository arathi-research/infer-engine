from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import deep256_campaign_capture as capture
import deep256_campaign_guard as guard
import deep256_campaign_policy as policy
from deep256_panel import Invalid
import run_deep256_decision_replay as replay
import test_deep256_campaign_pairs as pairs
import test_deep256_campaign_policy as recipes
from test_deep256_campaign_exposure import _suffix
from test_deep256_campaign_placement import panel
from test_deep256_replay_routes import line
import test_deep256_route_boundaries as boundaries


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

    def test_split_dispatches_are_not_merged_at_the_pcie_rounding_threshold(self):
        path = self.root/'split.dump'
        a = boundaries._cycle(6, 1).splitlines(keepends=True)
        b = boundaries._cycle(6, 2).splitlines(keepends=True)
        raw = b''.join(x+y for x, y in zip(a, b))
        digest = _put(path, raw)
        args = ('routes', str(path), '--source', 'synthetic', '--windows', '1')
        self.cli(*args, '--sha256', digest, status=1)
        result = json.loads(self.cli(*args, '--split12', '--sha256', digest))
        self.assertEqual(result['widths'], {'12': 1})
        self.assertEqual(result['miss_histogram'], {'1': 40, '2': 40})
        self.assertEqual(result['policies']['fraction_min1']['entries']['pcie'], 240)
        self.assertEqual(result['policies']['fraction']['entries']['pcie'], 0)
        for bad in (b''.join(a + b), raw + b[-1], raw[:-len(b[-1])],
                    raw.replace(b'1 6 8 1 |', b'1 5 8 1 |', 1), boundaries._cycle(5, 1) * 2):
            path.unlink()
            self.cli(*args, '--split12', '--sha256', _put(path, bad), status=1)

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

    def _archive(self, *, recording=False, fixed=False, warm_stop=False, outcome='rejected'):
        fixture, roster = recipes.Plan(), pairs.PairsTest()
        fixture.setUp()
        roster.setUp()
        run, directory = self.root/'public-9-1234abcd', self.root/'public-campaign-abcdefgh'
        work = run/'comparison'
        for path in (run, directory, work):
            path.mkdir(mode=0o700)
        track = guard.CAPTURE if recording else guard.MINIMUM if fixed else 'expert-placement'
        spec = (capture if recording else policy).prepare(fixture.stock, run, track)
        prior = 'expert-placement' if recording else guard.CAPTURE if fixed else 'draft-costs'
        parent = dict(event='finish', track=prior, restored=True, boot='private-marker', at=1, outcome='completed')
        spec['parent'] = _put(directory/(prior+'.jsonl'), [dict(event='reserve'), parent])
        bindings = roster.manifest
        for i, b in enumerate(bindings):
            b.update(n=28+i, request=guard.digest(['request', i]), render=guard.digest(['render', i]))
        plan = dict(run=str(run), campaign=str(directory), issue=9, track=track, binary='b'*64,
                    spec=spec, cfg=fixture.stock, trial=spec.get('trial', fixture.stock), cases=bindings,
                    profile='SOLO', seed=173, argv=spec['command'], stock_argv=policy.mtp.Profile.SOLO.argv(fixture.stock))
        if recording or fixed:
            old = dict(boot=parent['boot'], group='worker', unit='local', invocation='before')
            restored = dict(old, invocation='after')
            plan['predecessor'] = old
            _put(work/'before.json', old)
            _put(work/'restored.json', restored)
            _put(work/'verified.json', dict(idle=True, restarted=True, owner=restored))
        _put(run/'plan.json', plan)
        start = dict(event='reserve', track=track, issue=9, boot='private-marker', plan=guard.digest(plan),
                     prev=guard.digest(parent), at=2)
        finish = dict(event='finish', track=track, issue=9, boot=start['boot'], prev=guard.digest(start),
                      outcome=outcome, restored=True, elapsed=20)
        journal = _put(directory/(track+'.jsonl'), [start, finish])
        paging = dict(warning=outcome == 'rejected', violations=[], swap_out_pages=0)
        _put(work/'paging.json', paging)
        receipts, panels, observations = [], {}, {}
        for label in spec['order'] if recording or outcome == 'completed' else ('A1', 'B1'):
            arm = work/label
            arm.mkdir(mode=0o700)
            owner = dict(invocation=label)
            release = [dict(stopped=1, owner=owner)] + [dict(count=i, drained=True, gpu=[], sockets=[],
                       unit=dict(ActiveState='inactive', ControlGroup=''), paging=dict(violations=[]),
                       memory=dict(mem_available_bytes=53 << 30)) for i in range(1, 11)]
            lines, rows = panel(recording or label == 'B1')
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
            if recording or fixed:
                if label == spec['order'][0]:
                    _put(work/'release.jsonl', [dict(stopped=1, owner=old), *release[1:]])
                actual['env'].update(STRATA_OFFLINE='1', STRATA_START_RETRIES='0', STRATA_NO_PRESET='1',
                                     STRATA_KEEP_LEFTOVERS='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0')
            if fixed:
                lines = [s for s in lines if not any(k in s for k in
                         ('PCIe probe:', 'CPU share rule:', 'PCIe share:', 'STRATA_VERIFY_DEVICE_HITS='))]
                lines.insert(0, 'FileExpertSource: mapped pinned cache complement ready: resident 10.15 GiB, '
                             'pinned 10.15 GiB in 6 s; page-locked and mapped')
                if label.startswith('B'):
                    lines = [s.replace('90.0% (1440 hits / 1600 lookups)', '90.9% (1440 hits / 1584 lookups); '
                                       '16 more read by the GPU over PCIe or from another GPU (1.0% of all 1600 routed)')
                             for s in lines]
                saved.update(wall_s=50., tool_s=1.)
                for row in saved['cases']:
                    row.update(queue_s=0, ttft_s=1., visible_ttft_s=1., reply_s=1.5, verdict_s=2.)
            if recording:
                lines.insert(0, boundaries._HEADER)
                # Five verifier rows, exactly 160 nonresident entries per request.
                body = boundaries._cycle(1, 0) + boundaries._cycle(4, 1)
                chunks = [boundaries._region(boundaries._STARTUP, 0),
                          boundaries._region((12, 12, 3), 0) + body] + [body] * 23
                path = arm/capture.DUMP
                path.write_bytes(b''.join(chunks))
                path.chmod(0o600)
                saved.update(route_offsets=boundaries._offsets(chunks), route_identity=capture._position(path)[0])
                receipt = capture._seal(path, saved)
                if outcome == 'completed':
                    _put(run/'decision.json', dict(plan=start['plan'], deployment=False, result=receipt,
                                                   charged_s=1234, remaining_s=guard.TOTAL-1234))
            files = {'owner.json': owner, 'release.jsonl': release, 'panel.json': saved,
                     'effective.json': actual, 'end.json': actual, 'safety.json': dict(error=None),
                     'engine.log': ('\n'.join(lines)+'\n').encode(), 'worker.jsonl': [dict(phase='bind')],
                     'resources.jsonl': [dict(sample=1)], 'cases.jsonl': [dict(r, at=i) for i, r in enumerate(rows)]}
            if recording:
                files['capture.json'] = receipt
            if warm_stop and label == 'B1':
                files.pop('panel.json')
                files.pop('end.json')
                files['safety.json'].update(gpu_free_min_mib=1900, mem_available_min=40 << 30, peak_cgroup_bytes=26 << 30)
                files['cases.jsonl'] = [dict(event='invalid_output', name='warm', finish='stop', at=1,
                                             prompt_tokens=28, completion_tokens=2, cached_tokens=0)]
                first = next(i for i, s in enumerate(lines) if 'decode expert cache hit rate:' in s)
                files['engine.log'] = ('\n'.join(lines[:first+1])+'\n').encode()
                receipts.append({k: _put(arm/k, v) for k, v in files.items()})
                continue
            hashes = {k: _put(arm/k, v) for k, v in files.items()}
            result = dict(panel=guard.digest(saved), cases=hashes['cases.jsonl'], safety=files['safety.json'])
            hashes['result.json'] = _put(arm/'result.json', result)
            receipts.append(hashes)
            if fixed and outcome == 'completed':
                panels[label] = saved
                observations[label] = policy.audit(arm, saved, fixed=True)
        if fixed and outcome == 'completed':
            score = policy.evaluate(guard.MINIMUM, panels, bindings, observations)
            _put(run/'decision.json', dict(plan=start['plan'], deployment=False, result=score,
                                           charged_s=1234, remaining_s=guard.TOTAL-1234))
        return run, guard.digest([start, finish, paging, receipts]), journal

    def test_fixed_share_recomputes_complete_score_and_rejects_relabelled_result(self):
        run, receipt, journal = self._archive(fixed=True, outcome='completed')
        args = ('campaign', str(run), '--evidence-sha256', receipt, '--journal-sha256', journal)
        report = json.loads(self.cli(*args))
        decision = run/'decision.json'
        sealed = json.loads(decision.read_bytes())
        self.assertEqual(report['score_sha256'], guard.digest(sealed['result']))
        self.assertFalse(sealed['result']['eligible'])  # same wall time, no new solves
        for label, totals in report['panels'].items():
            self.assertEqual(totals['routes'], 22 * 1600)
            self.assertEqual(totals['nonresident'], 22 * 160)
            self.assertEqual(totals['offloaded'], 22 * 16 if label.startswith('B') else 0)
            self.assertEqual(totals['writers_offloaded'], 22 if label.startswith('B') else 0)
        decision.unlink()
        sealed['result']['eligible'] = True
        _put(decision, sealed)
        self.cli(*args, status=1)

    def test_rejected_fixed_share_returns_only_available_counters(self):
        run, receipt, journal = self._archive(fixed=True)
        args = ('campaign', str(run), '--evidence-sha256', receipt, '--journal-sha256', journal)
        result = json.loads(self.cli(*args))
        self.assertEqual(set(result['panels']), {'A1', 'B1'})
        self.assertEqual(result['panels']['B1']['offloaded'], 352)
        self.assertNotIn('score_sha256', result)
        _put(run/'decision.json', dict(deployment=False))
        self.cli(*args, status=1)

    def test_stopped_warmup_is_not_a_writer_and_must_not_have_a_result(self):
        run, receipt, journal = self._archive(fixed=True, warm_stop=True)
        args = ('campaign', str(run), '--evidence-sha256', receipt, '--journal-sha256', journal)
        result = json.loads(self.cli(*args))
        self.assertEqual(list(result['panels']), ['A1'])
        self.assertNotIn('score_sha256', result)
        self.assertEqual(result['rejected_warmup'], dict(arm='B1', generated=2, offered=3, accepted=0,
                         routes=1600, hits=1440, nonresident=160, pool=144, offloaded=16))
        arm = run/'comparison'/'B1'
        _put(arm/'result.json', dict(passed=False))
        self.cli(*args, status=1)
        (arm/'result.json').unlink()
        (arm/'worker.jsonl').write_bytes(b'{"phase":"other"}\n')
        self.cli(*args, status=1)

    def test_stopped_warmup_rejects_extra_requests_bad_fanout_and_mismatched_metadata(self):
        run, _, _ = self._archive(fixed=True, warm_stop=True)
        arm = run/'comparison'/'B1'
        data = replay._snapshot(arm, False, allow_warm_stop=True)[1]
        binding = json.loads((run/'plan.json').read_bytes())['cases'][0]
        record, = data['cases.jsonl']
        for records in ([record, record], [dict(record, name='writer')], [dict(record, completion_tokens=3)],
                        [dict(record, event='ungraded_sibling')], [dict(record, cached_tokens=False)]):
            with self.assertRaises(Invalid):
                replay._rejected_warm('B1', {**data, 'cases.jsonl': records}, binding)
        log = data['engine.log']
        for text in (log+log.splitlines()[-1]+'\n', log.replace('0 of 3', '0 of 4')):
            with self.assertRaises(Invalid):
                replay._rejected_warm('B1', {**data, 'engine.log': text}, binding)

    def test_completed_capture_replays_the_same_writer_range_but_never_measures(self):
        run, receipt, journal = self._archive(recording=True, outcome='completed')
        args = ('campaign', str(run), '--evidence-sha256', receipt, '--journal-sha256', journal)
        report = json.loads(self.cli(*args))
        self.assertEqual(report['original_outcome'], 'completed')
        self.assertFalse(report['deployment'] or report['measured'] or report['capture']['screen'])
        self.assertEqual(report['capture']['miss_bins'], {'0': 880, '1': 880, '2-6': 0, '7+': 0})
        span = report['capture']['writer_range']
        data = (run/'comparison'/capture.ARM/capture.DUMP).read_bytes()[span['start']:span['end']]
        path = self.root/'writers.dump'
        self.assertEqual(_put(path, data), span['sha256'])
        replayed = replay.replay_routes(path, span['sha256'], 44, 'synthetic', .15)
        self.assertEqual(report['capture']['replay']['policies'], replayed['policies'])
        (run/'decision.json').unlink()
        self.cli(*args, status=1)

    def test_host_warning_remains_rejected_and_handback_is_required(self):
        run, receipt, journal = self._archive(recording=True)
        args = ('campaign', str(run), '--evidence-sha256', receipt, '--journal-sha256', journal)
        report = json.loads(self.cli(*args))
        self.assertEqual(report['original_outcome'], 'rejected')
        self.assertEqual(report['capture']['placement']['misses'], 22 * 160)
        self.assertFalse(report['measured'] or report['deployment'])
        verified = run/'comparison'/'verified.json'
        proof = json.loads(verified.read_bytes())
        verified.unlink()
        _put(verified, dict(proof, restarted=False))
        self.cli(*args, status=1)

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
