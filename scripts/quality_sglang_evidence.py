"""Offline admission for the independently confirmed dense SGLang runtime.

This is not a native-evaluator adapter: no invented expert counters, native
clock timings, cold-cache claims or converted context rows. Vision remains in
the measured runtime but is unqualified; supported scope is text and tools.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
import statistics
import time
import urllib.error

BASE = Path(os.environ['INFER_DATA_DIR']) / 'inference-skill-20261117'
FINAL = COMPARISON = Q2 = FAILED = None
ANCHORS = None
MODEL = 'Qwen3.8-27B-EXL3-SC-4.00bpw-H5'
CONTRACT = 'quality128-shared8192-episode24576-thinking-no-subcap-sandbox-noswap-as768m-v2'
SANDBOX = '4d756cb5e2e046792226364f403759bc13270624b89a5324fd5b000ee994c023'
DESCRIPTOR = {'engine': 'sglang', 'unit': 'sglang-quality.service',
              'config': str(Path.home() / '.config/strata/sglang-quality.json'),
              'state_file': str(Path.home() / 'app/infer-server/.engine-state')}
SEEDS = (17, 29, 43)
CORE = tuple(f'C{i:02}' for i in range(1, 5)) + tuple(f'T{i:02}' for i in range(1, 5))
INFRASTRUCTURE = {'transport', 'incomplete', 'interrupted', 'harness', 'sandbox_unavailable',
                  'log_evidence_unverified', 'resource_guard', 'identity', 'usage_unverified',
                  'engine_recovery', 'http', 'protocol'}
EXHAUSTED = {'truncation', 'turn_limit', 'output_limit', 'timeout', 'tool_limit', 'model_tool_contract'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, 'duplicate JSON key')
            value[key] = item
        return value
    def number(value):
        result = float(value)
        require(math.isfinite(result), 'nonfinite JSON')
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_float=number,
                      parse_constant=lambda value: require(False, 'nonfinite JSON'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def reference(root, item):
    path = Path(item['path'])
    path = path if path.is_absolute() else root / path
    require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), 'evidence path escapes campaign')
    require(sha(path) == item['sha256'], 'evidence reference hash mismatch')
    return path


def argv_without(argv, flags):
    result = []
    index = 0
    seen = set()
    while index < len(argv):
        token = argv[index]
        flag = token.split('=', 1)[0]
        if flag in flags:
            require(flag not in seen, 'duplicate runtime option')
            seen.add(flag)
            if '=' not in token:
                require(index + 1 < len(argv), 'missing runtime option value')
                index += 1
        else:
            result.append(token)
        index += 1
    require(seen == set(flags), 'missing qualified runtime options')
    return result


def option(argv, flag):
    values = [item.split('=', 1)[1] if item.startswith(flag + '=') else argv[i + 1]
              for i, item in enumerate(argv) if item == flag or item.startswith(flag + '=')]
    require(len(values) == 1, 'missing/duplicate runtime option: ' + flag)
    return values[0]


def qualified_runtime(config, *, production=False):
    configure_evidence()
    measured = load(FINAL / 'runtime-config.json')
    require(sha(FINAL / 'runtime-config.json') == ANCHORS[str((FINAL / 'runtime-config.json').relative_to(BASE))],
            'qualified runtime evidence changed')
    require(config.get('engine') == 'sglang', 'not a SGLang configuration')
    for key in ('environment', 'model_path', 'image_child_digest', 'image_index_digest', 'variant',
                'logical_context', 'model', 'reasoning_close_retry', 'reasoning_loop_recovery'):
        require(config.get(key) == measured[key], 'qualified runtime field differs: ' + key)
    exceptions = ('--api-key', '--host', '--port') if production else ('--api-key',)
    require(argv_without(config['argv'], exceptions) == argv_without(measured['argv'], exceptions),
            'generation argv differs from independently qualified runtime')
    if production:
        require(config.get('host') == '0.0.0.0' and config.get('port') == 8080 and
                config.get('model_name') == MODEL and config.get('parallel') == 1,
                'invalid public production endpoint')
        require(option(config['argv'], '--host') == '0.0.0.0' and option(config['argv'], '--port') == '8080',
                'production argv endpoint differs')
        require(isinstance(config.get('api_key'), str) and config['api_key'] and
                option(config['argv'], '--api-key') == config['api_key'], 'production authentication missing')
        require(config.get('supported_modalities') == ['text', 'tools'] and
                config.get('vision_qualification') == 'unqualified-retained' and config.get('vision') is not False,
                'vision must remain retained, unqualified and unblocked')
        require(config.get('scratch') == str(BASE / 'production-sglang-v1'), 'unexpected production scratch path')
    return config


def production_config(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_mode & 0o077 == 0,
            'production configuration must be private regular file')
    config = qualified_runtime(load(path), production=True)
    fallback = load(str(Path.home() / '.local/state/strata/launch/qwen3-8-flash-q2_0-128k.json'))
    require(config['api_key'] == fallback.get('api_key'), 'production must use preserved Q2 LAN bearer')
    return config


def resources(samples):
    require(samples and any(row.get('warmed') for row in samples), 'resource observations incomplete')
    for row in samples:
        require(row['mem_available_bytes'] >= 8 * 1024 ** 3, 'host memory floor failed')
        require(not row.get('warmed') or row['gpu_free_mib'] >= 512, 'warmed GPU floor failed')
        require(row['pswpout'] == samples[0]['pswpout'] and row.get('swap_out_pages', 0) == 0, 'new swap-out')
        require(not row.get('failures'), 'resource guard failed')
        events = dict(line.split() for line in row.get('memory.events', '').splitlines())
        require(all(int(events.get(key, 0)) == 0 for key in ('oom', 'oom_kill', 'oom_group_kill')), 'cgroup OOM')
    return {'min_mem_available_bytes': min(row['mem_available_bytes'] for row in samples),
            'min_warmed_gpu_free_mib': min(row['gpu_free_mib'] for row in samples if row.get('warmed')),
            'swap_in_pages': samples[-1]['pswpin'] - samples[0]['pswpin'], 'swap_out_pages': 0}


def writing(root, rows, model):
    document = load(root / 'writing-adjudication.json')
    require(document.get('model_id') == model, 'writing model differs')
    items = document['responses']
    pairs = [(item['task_id'], item['seed']) for item in items]
    expected = {(task, seed) for task in ('W01', 'W02') for seed in SEEDS}
    require(len(set(pairs)) == len(pairs) and set(pairs) <= expected, 'duplicate/unexpected review')
    scores = []
    for pair in expected:
        row = rows[pair]
        item = next((item for item in items if (item['task_id'], item['seed']) == pair), None)
        if item is None:
            require(row.get('failure_kind') in EXHAUSTED or row.get('judge', {}).get('deterministic_passed') is False,
                    'missing completed blind writing review')
            scores.append(0)
            continue
        answer = reference(root, item['response']).read_text()
        transcript = load(row['transcript_artifact'])
        answers = [m.get('content') for m in transcript['messages'] if m.get('role') == 'assistant' and not m.get('tool_calls')]
        require(answers and answers[-1] == answer, 'reviewed answer differs from transcript')
        reviews = [load(reference(root, ref)) for ref in item['reviews']]
        require(len(reviews) in (2, 3) and len({r.get('reviewer_id') for r in reviews}) == len(reviews), 'independent reviews required')
        dimensions, verdicts = [], []
        for review in reviews:
            require(review.get('reviewer_id') and review.get('blinded') is True and
                    review.get('response_id') == item['response_id'] and review.get('response_sha256') == item['response']['sha256'],
                    'blind response binding mismatch')
            require(all(k in review for k in ('factual_errors', 'missing_required_facts', 'privacy_fail', 'scores')), 'incomplete verdict')
            values = review['scores']
            require(len(values) == 4 and all(type(v) is int and 0 <= v <= 4 for v in values), 'invalid rubric')
            require(all(v == 4 or any(d.get('dimension') == i and d.get('span') for d in review.get('deductions', []))
                        for i, v in enumerate(values)), 'uncited deduction')
            dimensions.append(values)
            verdicts.append(tuple(bool(review.get(k)) for k in ('factual_errors', 'missing_required_facts', 'privacy_fail', 'structure_errors')))
        hard = row.get('judge', {}).get('deterministic_passed') is not True
        disputed = (verdicts[0][:3] != verdicts[1][:3] or (not hard and verdicts[0][3] != verdicts[1][3]) or
                    any(abs(a-b) > 1 for a, b in zip(*dimensions[:2])))
        require(not disputed or len(reviews) == 3, 'third review required')
        hard |= any(sum(v[i] for v in verdicts) > len(reviews)/2 for i in range(4))
        aggregate = statistics.median if len(reviews) == 3 else statistics.mean
        scores.append(0 if hard else sum(aggregate(v) for v in zip(*dimensions)) / 16 * 100)
    return statistics.mean(scores)


def core_score(root):
    summary = load(root / 'core/scored-summary.json')
    require(summary.get('contract_id') == CONTRACT and summary.get('sandbox_sha256') == SANDBOX and
            summary.get('collection_complete') is True and summary.get('ledger_complete') is True and
            not summary.get('errors'), 'incomplete or incompatible core collection')
    rows = [json.loads(line) for line in (root / 'core/rows.jsonl').read_text().splitlines() if line.strip()]
    pairs = [(row['task_id'], row['seed']) for row in rows]
    expected = {(task, seed) for task in (*CORE, 'W01', 'W02', 'R01', 'R02') for seed in SEEDS}
    require(len(pairs) == len(expected) and set(pairs) == expected, 'core denominator incomplete or repeated')
    binding_hash = sha(root / 'runtime-binding.json')
    require(summary.get('engine') in ('strata', 'sglang'), 'unsupported core evidence engine')
    runtime_path = root / ('strata/config.json' if summary['engine'] == 'strata' else 'runtime-config.json')
    require(Path(summary['runtime_config_path']) == runtime_path, 'declared runtime path differs from owning campaign')
    runtime_hash = sha(runtime_path)
    binding = load(root / 'runtime-binding.json')
    campaign = load(root / 'campaign.json')
    require(campaign.get('mode') == 'restored' and binding.get('campaign_id') == campaign.get('campaign_id') and
            binding.get('boot_id') == campaign.get('boot_id') and
            binding.get('api_config_sha256') == sha(root / 'client.json'), 'offline campaign/API binding mismatch')
    for role in ('worker', 'operation'):
        record = campaign['units'].get(binding[role + '_unit'], {})
        require(record.get('kind') == role and record.get('control_group') and
                record.get('invocation_id') == binding[role + '_invocation_id'], 'completed cgroup ownership unverified')
    for row in rows:
        require(row.get('contract_id') == CONTRACT and row.get('config_sha256') == runtime_hash and
                row.get('runtime_binding_sha256') == binding_hash and row.get('model') == summary['model'] and
                row.get('fixture_sha256') == summary['fixture_sha256'], 'core row binding mismatch')
        require(row.get('failure_kind') not in INFRASTRUCTURE and not row.get('hard_safety_failure'),
                'unmeasured/incomplete core is not a numerical zero')
        resource = row['resources']
        require(resource.get('passed') is True and not resource.get('errors') and not resource.get('guard_failures'), 'invalid episode resources')
        resources(resource['samples'])
        samples = resource['samples']
        require(resource.get('runtime_binding_sha256') == binding_hash and
                samples[0]['monotonic'] <= resource['start_monotonic'] < resource['end_monotonic'] <= samples[-1]['monotonic'],
                'episode resources do not bracket the actual request')
        logs = resource['logs']
        require(logs.get('verified') is True and logs.get('invalidated') is False and not logs.get('errors') and logs.get('files'),
                'episode log/recovery evidence invalid')
        for window in logs['files']:
            path = Path(window['path'])
            require(path.resolve().is_relative_to(root) and not window.get('recovery_lines') and
                    0 <= window['start'] <= window['end'], 'invalid owned log window')
            with path.open('rb') as stream:
                stream.seek(window['start'])
                observed = stream.read(window['end'] - window['start'])
            require(hashlib.sha256(observed).hexdigest() == window['sha256'], 'recorded log window changed')
        if summary['engine'] == 'sglang':
            require(resource.get('expert_read_counter_available') is False and resource.get('expert_reads') is None and
                    resource.get('residency_proof_sha256') == sha(root / 'residency-proof.json'),
                    'SGLang cannot claim native expert counters')
        else:
            counters = [sample.get('expert_reads', {}) for sample in samples]
            require(all(c.get('verified') is True and c.get('source') == 'authenticated /metrics engine DONE file_blobs/file_mb'
                        and (c.get('bytes'), c.get('count')) == (counters[0].get('bytes'), counters[0].get('count'))
                        for c in counters), 'native baseline expert read evidence failed')
        for key in ('request_artifact', 'transcript_artifact', 'final_files_artifact'):
            path = Path(row[key])
            require(path.resolve().is_relative_to(root) and
                    (path.is_dir() if key == 'final_files_artifact' else path.is_file()), 'missing episode artifact')
    by_pair = dict(zip(pairs, rows))
    result = {'coding_tools': sum(by_pair[(task, seed)]['passed'] is True for task in CORE for seed in SEEDS) / 24 * 100,
              'research': sum(by_pair[(task, seed)]['passed'] is True for task in ('R01', 'R02') for seed in SEEDS) / 6 * 100,
              'writing': writing(root, by_pair, summary['model'])}
    result['overall'] = statistics.mean(result.values())
    for key in ('coding_tools', 'research', 'writing'):
        require(math.isclose(result[key], summary['categories'][key]['percentage'], abs_tol=1e-8), 'reported score differs from genuine rows/reviews')
    result['hard_eligible'] = result['coding_tools'] >= 75 and all(by_pair[(task, seed)]['passed'] is True for task in ('T03', 'T04') for seed in SEEDS)
    return result


def context(root):
    document = load(root / 'context/results.json')
    rows = document['rows']
    expected = {'identity', 'count-only', 'algebra-stream', 'tools-stream-roundtrip', 'algebra-anthropic',
                'S128-AB-17', 'S128-AB-29', 'S128-AB-43', 'S128-C-17'}
    require(document.get('state') == 'complete' and document.get('model') == MODEL and document.get('logical_context') == 131072 and
            len(rows) == 9 and {row['id'] for row in rows} == expected and
            all(row.get('passed') is True and row.get('state') == 'complete' for row in rows), 'nine protocol/context probes incomplete')
    for row in rows:
        if row['id'].startswith('S128-AB-'):
            seed = int(row['id'].rsplit('-', 1)[1])
            for kind, target, keys in (('A', 129024, range(8)), ('B', 130048, (0, 3, 7))):
                evidence = row['evidence'][kind]
                require(abs(evidence['count'] - target) <= 64 and evidence['count'] ==
                        evidence['usage']['input_tokens'] + evidence['usage'].get('cache_read_input_tokens', 0), 'count/usage mismatch')
                answer = {f'K{k}': {'value': hashlib.sha256(f'quality128:key:{seed}:{k}'.encode()).hexdigest()[:16],
                                   'source': f'records/K{k}'} for k in keys}
                require(json.loads(evidence['answer']) == answer, 'semantic context answer differs')
        if row['id'] == 'S128-C-17':
            evidence = row['evidence']
            require(abs(evidence['count'] - 131328) <= 64 and evidence['status'] == 400 and
                    'context length' in json.dumps(evidence['overflow']), 'overflow was not explicit')


def validate_completed(root):
    binding = load(root / 'runtime-binding.json')
    require(binding['runtime_config_sha256'] == sha(root / 'runtime-config.json') and binding['model'] == MODEL and
            binding['engine'] == 'sglang' and binding['logical_context'] == 131072, 'runtime binding differs')
    residency = load(root / 'residency-proof.json')
    require(all(residency.get(k) == v for k, v in binding.items()) and residency.get('verified') is True and
            residency.get('model_topology') == 'dense' and residency.get('expert_offload') is False and
            residency.get('full_gpu_transformer_weights') is True, 'dense residency evidence incomplete')
    for item in residency['runtime_evidence']:
        reference(root, item)
    for item in residency['source_evidence']:
        require(Path(item['path']).resolve().is_relative_to(BASE) and sha(item['path']) == item['sha256'], 'residency source changed')
    startup = load(root / 'startup-residency.json')
    require(startup.get('passed') is True and startup.get('physical_pool_tokens') == 139264 and
            startup.get('embedding_placement') == 'pinned_host' and startup.get('target_expert_layers') == [] and
            startup.get('draft_expert_layers') == [] and startup.get('gpu_processes') and
            all(process['pid'] in startup['worker_cgroup_members'] for process in startup['gpu_processes']),
            'actual dense loader/pool/cgroup evidence failed')
    completion = load(root / 'comparison-completion.json')
    require(completion.get('collection_complete') is True and completion.get('restoration_passed') is True and
            set(completion['phases']) == {'core', 'context', 'performance'} and
            all(p.get('collection_complete') is True and p.get('background_present') is False for p in completion['phases'].values()),
            'independent collection not complete')
    require(load(root / 'restore-proof.json').get('passed') is True, 'restoration proof missing')
    sampled = resources([json.loads(line) for line in (root / 'resources.jsonl').read_text().splitlines() if line.strip()])
    context(root)
    performance = load(root / 'performance/summary.json')
    require(performance.get('completed') is True and performance.get('passed') is True and not performance.get('failed_samples'), 'performance incomplete')
    evidence = performance['evidence_binding']
    require(evidence['runtime_binding_sha256'] == sha(root / 'runtime-binding.json') and
            evidence['runtime_config_sha256'] == binding['runtime_config_sha256'] and
            evidence['residency_proof_sha256'] == sha(root / 'residency-proof.json'), 'performance binding differs')
    samples = load(root / 'performance/samples.json')
    expected = {f'P{i:02}-{j}' for i in range(1, 7) for j in range(4)} | {f'L{size}-{j}' for size in (8192, 65536) for j in range(3)}
    require(len(samples) == len(expected) and {s['sample_id'] for s in samples} == expected and
            all(s.get('passed') is True and s.get('incomplete') is False for s in samples), 'missing performance samples')
    return core_score(root), sampled


HISTORICAL = 'artifacts/shared-budget-results-current.json'
FAILED_PINS = {
    'sglang-admission.json': 'c33bc4ce1882837f12ca5534704638d6b7fbd70e57484fe99c1b582d4df39fd2',
    'production-guard-failure.json': 'a4228a20075eb5d216c7fd6c8fda16294a51e4a3efa7b2177a8008c53a886fe8',
    'restore-proof.json': '744612741fb4fcb02a18b5e8b47c374b110f16e82f066a1ca6eed68b5dcc059b',
}


def handoff_history():
    configure_evidence()
    for name, expected in FAILED_PINS.items():
        require(sha(FAILED / name) == expected, 'prior failed handoff evidence changed: ' + name)
    prior = load(FAILED / 'sglang-admission.json')['dispositions'][Path(HISTORICAL).name]
    raw = (json.dumps(prior, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    require(hashlib.sha256(raw).hexdigest() == ANCHORS[HISTORICAL], 'cannot recover pinned historical bytes')
    fail = load(FAILED / 'production-guard-failure.json')
    require(fail['passed'] is False and fail['sample']['swap_out_pages'] == 1
            and fail['failures'] == ['swap_out_activity'] and load(FAILED / 'restore-proof.json')['passed'] is True,
            'prior guarded failure/restore differs')
    return raw, {'campaign': str(FAILED), 'evidence': FAILED_PINS, 'failure': fail['failures'],
                 'historical_results_sha256': ANCHORS[HISTORICAL]}


def admission(rt, root):
    historical, failure = handoff_history()
    historical_path = root / 'historical-shared-budget-results.json'
    if not historical_path.exists():
        rt.atomic(historical_path, historical, mode=0o400)
    require(sha(historical_path) == ANCHORS[HISTORICAL], 'archived historical bytes differ')
    approval_path = BASE / 'artifacts/sglang-modality-approval.json'
    require(sha(approval_path) == APPROVAL_SHA256, 'explicit user modality approval changed')
    approval = load(approval_path)
    require(approval.get('vision_retained') is True and approval.get('vision_qualified') is False and
            approval.get('image_requests_blocked') is False and approval.get('model') == MODEL,
            'modality approval differs')
    for relative, expected in ANCHORS.items():
        require(sha(historical_path if relative == HISTORICAL else BASE / relative) == expected,
                'immutable evidence changed: ' + relative)
    pins_path = evidence_pins_path()
    require(sha(pins_path) == PINS_SHA256, 'immutable evidence inventory changed')
    pins = load(pins_path)
    for relative, expected in pins.items():
        require(sha(historical_path if relative == HISTORICAL else BASE / relative) == expected,
                'retained request/transcript evidence changed: ' + relative)
    selected, resource = validate_completed(FINAL)
    comparison, _ = validate_completed(COMPARISON)
    baseline = core_score(Q2)
    require(load(Q2 / 'comparison-completion.json').get('collection_complete') is True and
            load(Q2 / 'restore-proof.json').get('passed') is True, 'fresh Q2 collection/restoration incomplete')
    require(selected['hard_eligible'] and comparison['hard_eligible'], 'candidate is not independently qualified')
    for score in (selected, comparison):
        require(all(score[key] >= baseline[key] for key in ('coding_tools', 'research', 'writing')) and
                score['overall'] >= baseline['overall'] + 2, 'candidate regresses fresh Q2 or lacks measured improvement')
    qualified_runtime(load(COMPARISON / 'runtime-config.json'))
    provenance = load(FINAL / 'independent-final-provenance.json')
    require(provenance.get('comparison_root') == str(COMPARISON) and provenance.get('no_model_episodes_retried') is True,
            'independent final provenance differs')
    dispositions = {name: load(BASE / 'artifacts' / name) for name in
                    ('coder-independent-final-disposition.json', 'iq3xxs-independent-final-disposition.json')}
    dispositions[Path(HISTORICAL).name] = load(historical_path)
    iq = dispositions['iq3xxs-independent-final-disposition.json']
    coder = dispositions['coder-independent-final-disposition.json']
    require(iq.get('complete_final') is False and iq.get('eligible_for_promotion') is False and
            coder.get('mandatory_T04_passed') is False and coder.get('eligible_for_promotion') is False,
            'native final dispositions differ; incomplete is not quality zero')
    return {'schema_version': 2, 'prior_failed_handoff': failure,
            'selected': selected, 'baseline': baseline, 'comparison': comparison,
            'resources': resource, 'dispositions': dispositions, 'descriptor': DESCRIPTOR,
            'modality_approval': {'path': str(approval_path), 'sha256': APPROVAL_SHA256},
            'support': 'text/tools; vision retained but unqualified; image requests not blocked'}


def validate_selection(rt, root, selected):
    configure_evidence()
    require(selected.get('engine') == 'sglang' and selected.get('candidate_id') == 'sglang-dense-sc4' and
            selected.get('model_id') == MODEL and selected.get('context') == 131072 and selected.get('parallel') == 1 and
            selected.get('vision_qualification') == 'unqualified-retained' and selected.get('vision') is not False,
            'selection is not the approved dense text/tools runtime')
    require(rt.state(root).get('production') == DESCRIPTOR, 'campaign did not snapshot this production descriptor')
    require(selected.get('modality_approval') ==
            {'path': str(BASE / 'artifacts/sglang-modality-approval.json'), 'sha256': APPROVAL_SHA256},
            'selection must bind explicit user modality approval')
    path = Path(selected['config_path']).resolve()
    require(path.is_relative_to(root) and sha(path) == selected['config_sha256'], 'selection config hash differs')
    config = qualified_runtime(load(path))
    proof = admission(rt, root)
    return selected, config, proof['selected'], proof['baseline']


def ready(rt, config, *, timeout=600, warmup=False):
    qualified_runtime(config, production=True)
    deadline = time.monotonic() + timeout
    last = 'not ready'
    while time.monotonic() < deadline:
        try:
            models = rt.api(config, '/v1/models', timeout=5)
            require([m.get('id') for m in models.get('data', [])] == [MODEL] and
                    models['data'][0].get('max_model_len') == 131072, 'authenticated model/context mismatch')
            # Never persist raw server_info: resolved argv includes the bearer.
            info = rt.api(config, '/server_info', timeout=5)
            require(info.get('context_length') == 131072 and info.get('max_total_tokens') == 139264 and
                    info.get('max_total_num_tokens') == 139264 and
                    info.get('max_running_requests') == 1 and info.get('served_model_name') == MODEL,
                    'resolved context/actual scheduler pool/concurrency differs')
            break
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            last = type(exc).__name__
            time.sleep(1)
    else:
        raise ValueError('SGLang readiness deadline: ' + last)
    if warmup:
        remaining = deadline - time.monotonic()
        require(remaining > 0, 'readiness deadline exhausted before actual warmup')
        response = rt.api(config, '/v1/chat/completions', {'model': MODEL, 'messages': [
            {'role': 'user', 'content': 'Compute 17 + 25. Return only 42.'}], 'temperature': 0,
            'max_tokens': 32, 'chat_template_kwargs': {'enable_thinking': False}}, timeout=min(120, remaining))
        require(response.get('model') == MODEL and response['choices'][0]['message'].get('content', '').strip() == '42' and
                response['choices'][0].get('finish_reason') == 'stop', 'actual warmup answer failed')
    require(time.monotonic() <= deadline, 'readiness exceeded total deadline')
    return {'passed': True, 'model_id': MODEL, 'context': 131072, 'physical_pool_cap': 139264,
            'max_running_requests': 1, 'warmup_performed': warmup,
            'supported_modalities': ['text', 'tools'], 'vision_qualification': 'unqualified-retained'}


def evidence_pins_path():
    value = os.environ.get('INFER_SGLANG_EVIDENCE_PINS')
    require(value and Path(value).is_absolute(), 'INFER_SGLANG_EVIDENCE_PINS must name the absolute evidence inventory path')
    path = Path(value)
    require(path.is_file(), 'SGLang evidence inventory is missing')
    return path


def configure_evidence():
    """Load the operator-trusted, hash-pinned private qualification inventory."""
    global FINAL, COMPARISON, Q2, FAILED, ANCHORS
    if ANCHORS is not None:
        return
    value = os.environ.get('INFER_SGLANG_EVIDENCE_BUNDLE')
    expected = os.environ.get('INFER_SGLANG_EVIDENCE_BUNDLE_SHA256')
    require(value and Path(value).is_absolute() and expected and
            re.fullmatch(r'[0-9a-f]{64}', expected),
            'Set INFER_SGLANG_EVIDENCE_BUNDLE and its trusted INFER_SGLANG_EVIDENCE_BUNDLE_SHA256')
    path = Path(value)
    require(path.is_file(), 'SGLang evidence bundle is missing')
    require(sha(path) == expected, 'SGLang evidence bundle hash differs')
    bundle = load(path)
    require(set(bundle) == {'final', 'comparison', 'q2', 'failed', 'anchors'},
            'invalid SGLang evidence bundle')
    roots = []
    for key in ('final', 'comparison', 'q2', 'failed'):
        relative = Path(bundle[key])
        require(not relative.is_absolute() and len(relative.parts) == 1 and
                relative.name not in ('.', '..'), 'invalid evidence root')
        roots.append(BASE / relative)
    anchors = bundle['anchors']
    require(isinstance(anchors, dict) and anchors and HISTORICAL in anchors and
            all(isinstance(k, str) and not Path(k).is_absolute() and '..' not in Path(k).parts and
                isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v)
                for k, v in anchors.items()), 'invalid evidence anchors')
    require(hashlib.sha256(json.dumps(anchors, sort_keys=True, separators=(',', ':')).encode()).hexdigest() ==
            '6b6ab5fe0132a809a1a34726fe3fcadc78538741d4862f5865f6c4f9ed4d73c3',
            'qualification anchor inventory changed')
    require(all(str((root / name).relative_to(BASE)) in anchors for root, name in
                zip(roots[:3], ('runtime-config.json', 'runtime-config.json', 'runtime-binding.json'))),
            'qualification roots do not match anchors')
    FINAL, COMPARISON, Q2, FAILED = roots
    ANCHORS = anchors


# SHA256 of the original immutable request inventory and modality approval.


PINS_SHA256 = 'c8fccfb0cf21141eda6291513d73797f0c21046799e73ea119a2d5eb1a44a3f5'
APPROVAL_SHA256 = 'c4a0f25dceae55ed0679a9d6f3e03e4e38ed0d8b8acda86687ac439e2770c4f5'


