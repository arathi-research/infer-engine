"""Pin the metrics release and corrected stream guard without revising an old campaign."""
import os
from pathlib import Path
import subprocess
import sys

import deep256_host as h
from deep256_host import guard, need
import deep256_panel as panel
import run_deep256 as runner
from run_deep256_repairs import parent_path

PARENT_ID = '5c04740be5cf266f283dc2efb6dfb36d8686be768951cffe5a07827de14c199e'
RELEASE = guard.BASE/'picker-qwen4-metrics-v1/release.json'
RELEASE_SHA = '8dbf502e2a0931b3ce7547ca3b204266237802d1922bbe129859143d1f10d9e8'
PANEL_SHA = '3768ef92b7054cc5a2d651c257d7970856a03822c35f93ae07280164fdef2269'


def _pin(path, sha):
    stamp = runner.stamp(path)
    need(path.resolve(strict=True) == path and guard.sha(path) == sha and runner.stamp(path) == stamp,
         'unapproved successor input: ' + path.name)
    return dict(sha256=sha, stamp=stamp)


def _inputs(parent):
    files = parent['files'].copy()
    # Bind the checkout actually used for measurement, not a mutable main checkout.
    old = Path.home() / 'dev/infer-server/research/qwen4'
    for key, entry in parent['files'].items():
        path = Path(key)
        if path.parent == old:
            del files[key]
            sha = PANEL_SHA if path.name == 'deep256_panel.py' else entry['sha256']
            files[str(h.R/path.name)] = _pin(h.R/path.name, sha)
    files[str(RELEASE)] = _pin(RELEASE, RELEASE_SHA)
    release = guard.load(RELEASE)
    predecessor = guard.BASE/'picker-qwen4-boot-256k-v1/release.json'
    files[str(predecessor)] = _pin(predecessor, release['predecessor_sha256'])
    for name, binding in release['files'].items():
        path = h.APP/'scripts'/name
        if name == 'picker_local_native.py':
            need(files[str(path)]['sha256'] == binding['before_sha256'], 'wrong native predecessor')
        files[str(path)] = _pin(path, binding['sha256'])
    return files


def frozen(run, *, prepare):
    parent_dir = parent_path()
    parent = guard.load(parent_dir/'manifest.json')
    need(runner.digest(parent) == PARENT_ID and (parent_dir/'manifest.json').samefile(parent_dir/'configs'/(PARENT_ID+'.json')),
         'unknown parent campaign')
    need(h.rt.picker_authority(h.MODEL) == h.OLD and h.control() == parent['cfg'], 'authority or recipe drift')
    manifest = dict(parent=PARENT_ID, scope='failure-only reviewer comparison', files=_inputs(parent),
                    cfg=parent['cfg'], fixtures=panel.fixtures().digest, seed=parent['seed'])
    mid = runner.digest(manifest)
    if prepare:
        (run/'configs').mkdir(mode=0o700)
        path = run/'configs'/(mid+'.json')
        h.save(path, manifest)
        os.link(path, run/'manifest.json')
        # The detector is part of the panel fingerprint. Regenerate, never relabel old counts.
        subprocess.run([sys.executable, '-B', h.R/'deep256_fixture_pool.py', '--run-dir', run], check=True)
    current, fixtures = runner.frozen(run, panel)
    need(current == manifest, 'successor campaign drift')
    old = parent_dir/'cpu-fixtures'/(PARENT_ID+'.json')
    need(guard.sha(old) == 'ee518f6be85b756d3b9b1672cee7d1f9065714073c539de8edcfeb242f72d0b0', 'old counts changed')
    new = run/'cpu-fixtures'/(mid+'.json')
    need(guard.load(old)['samples'] == guard.load(new)['samples'], 'rendered workload drift')
    return current, fixtures


def verify_workload(plan):
    path = os.environ.get('DEEP256_RETRY_PRIOR_PLAN')
    if not path:
        raise SystemExit('DEEP256_RETRY_PRIOR_PLAN must name the historical retry plan')
    prior = guard.load(Path(path))
    need(runner.digest(prior) == 'aca109b3726721524223f367c8377d12e3b22b56698f88725ea4088f97d4234d', 'unknown prior plan')
    for key in ('cfg', 'binary', 'seed', 'order', 'seconds'):
        need(plan[key] == prior[key], 'prior plan drift: ' + key)
    for name, sha in prior['sources'].items():
        if name not in ('deep256_panel.py', 'deep256_repairs.py', 'run_deep256_retry.py'):
            need(plan['sources'][name] == sha, 'policy drift: ' + name)
    for key in ('checks_sha256', 'sandbox_sha256'):
        need(plan['repairs'][key] == prior['repairs'][key], 'checker drift')
    for task, original in zip(plan['repairs']['tasks'], prior['repairs']['tasks'], strict=True):
        # The panel file includes the detector. Its extracted metric function must be byte-identical.
        if original['source'] == 'research/qwen4/deep256_panel.py':
            original = dict(original, source_sha256=PANEL_SHA)
        need(task == original, 'repair evidence drift: ' + original['name'])
