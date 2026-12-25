"""Offline, SHA-bound v2 native provenance; never resumes historical lifecycles."""
from pathlib import Path
import hashlib
import importlib.util
import io
import sys
import json
import signal
import os
import re
import stat

CONTRACT = 'quality128-shared8192-episode24576-thinking-no-subcap-sandbox-noswap-as768m-v2'
SANDBOX_SHA = '4d756cb5e2e046792226364f403759bc13270624b89a5324fd5b000ee994c023'
FIXTURE_SHA = 'b7d576b77c4c2c442d06ceb5f91e168597b3249e9eeef0d4b7b90c071d076c8f'
INFRASTRUCTURE = {'transport', 'incomplete', 'interrupted', 'harness', 'sandbox_unavailable',
                  'log_evidence_unverified', 'resource_guard', 'identity', 'usage_unverified',
                  'engine_recovery', 'http', 'protocol', 'context_unverified'}
EXHAUSTED = {'truncation', 'turn_limit', 'output_limit', 'timeout', 'tool_limit', 'model_tool_contract'}
K0 = {'pool_workers': 13, 'pool_affinity': 'all', 'host_core': 'first',
      'kv_resident': None, 'pcie_frac': None, 'vram_reserve_mib': 1280}
LIMITS = {'request_s': 600, 'episode_s': 1800, 'assistant_turns': 12, 'tool_calls': 24,
          'max_tokens': 8192, 'output_tokens': 24576, 'temperature': 0}
RECOVERY = re.compile(r'sending the request again once|nonfinite|non-finite|reasoning.*recover|thinking (?:capped|limited) at', re.I)


def resolve(rt, root, value):
    path = Path(value)
    path = root / path if not path.is_absolute() else path
    rt.require(not path.is_symlink(), 'evidence symlink forbidden')
    path = path.resolve()
    if path.is_relative_to(root):
        rt.require(path.is_file(), 'missing campaign evidence')
        return path
    index_path = root / 'native-import-index.json'
    rt.require(index_path.is_file(), 'external evidence requires immutable import')
    index = rt.load(index_path)
    rt.require(rt.digest(root / 'native-import-manifest.json') == index['manifest_sha256'], 'import manifest changed')
    entry = rt.load(root / 'native-import-manifest.json')['files'].get(str(path))
    rt.require(entry is not None, 'unimported historical path: ' + str(path))
    target = root / entry['path']
    rt.require(target.resolve().is_relative_to(root / 'native-import') and not target.is_symlink()
               and target.is_file() and not target.stat().st_mode & 0o222
               and rt.digest(target) == entry['sha256'], 'imported evidence changed')
    return target


def campaign_reference(rt, base, reference):
    """Relative evidence paths belong to their campaign, never the process cwd."""
    path = Path(reference['path'])
    if not path.is_absolute():
        rt.require('..' not in path.parts, 'relative evidence escapes its campaign')
        path = Path(base) / path
    rt.require(path.is_absolute(), 'evidence campaign base must be absolute')
    return dict(reference, path=str(path))


def writing_base(rt, root, reference):
    original = Path(campaign_reference(rt, root, reference)['path']).resolve()
    if original.is_relative_to(root):
        return root
    resolve(rt, root, original)
    manifest = rt.load(root / 'native-import-manifest.json')
    matches = [item for item in manifest['specification']['comparisons']
               if Path(item['writing']['path']).resolve() == original
               and item['writing']['sha256'] == reference['sha256']]
    rt.require(len(matches) == 1, 'imported adjudication has no unique campaign base')
    return Path(matches[0]['root']).resolve()


def logs(rt, root, evidence):
    rt.require(evidence.get('verified') is True and evidence.get('invalidated') is False
               and not evidence.get('errors') and evidence.get('files'), 'unverified log window')
    for item in evidence['files']:
        data = resolve(rt, root, item['path']).read_bytes()
        start, end = item['start'], item['end']
        rt.require(type(start) is int and type(end) is int and 0 <= start <= end <= len(data), 'invalid log offsets')
        window = data[start:end]
        text = window.decode('utf-8', errors='replace')
        rt.require(hashlib.sha256(window).hexdigest() == item['sha256'] and not item.get('recovery_lines')
                   and not RECOVERY.search(text) and not rt.FATAL.search(text), 'recovery/log hash failure')


def resources(rt, row):
    proof = row.get('resources', {})
    rt.require(proof.get('passed') is True and not proof.get('guard_failures') and not proof.get('errors'), 'invalid row resource proof')
    samples = proof.get('controller_samples', [])
    rt.require(samples, 'missing actual controller samples')
    if proof.get('start_monotonic') is not None:
        rt.require(0 <= proof['start_monotonic'] - samples[0]['monotonic'] <= 3
                   and samples[-1]['monotonic'] > proof['end_monotonic'],
                   'resource evidence does not bracket the episode')
    swap = samples[0]['pswpout']
    counters = None
    previous = None
    for sample in samples:
        rt.require(sample.get('warmed') is True and sample['mem_available_bytes'] >= 8 * 1024**3
                   and sample['gpu_free_mib'] >= 512 and sample['pswpout'] == swap
                   and not sample.get('failures') and not sample.get('guard_failures'), 'row resource guard failed')
        stamp = sample['monotonic']
        rt.require(previous is None or 0 < stamp - previous <= 3, 'resource sampling gap')
        previous = stamp
        expert = sample.get('expert_reads', {})
        rt.require(expert.get('verified') is True and expert.get('source') ==
                   'authenticated /metrics engine DONE file_blobs/file_mb', 'unverified native expert counters')
        current = (expert['bytes'], expert['count'])
        rt.require(counters is None or current == counters, 'expert reads during episode')
        counters = current
        events = dict(line.split() for line in sample.get('memory.events', '').splitlines())
        rt.require(not any(int(events.get(key, 0)) for key in ('oom', 'oom_kill', 'oom_group_kill')), 'cgroup OOM')



def wire_result(rt, root, response, model, *, cancelled=False):
    """Replay captured SSE through the frozen, unchanged strict transport parser."""
    name = '_quality_native_frozen_evaluator'
    if name not in sys.modules:
        path = root / 'native-evaluator.py'
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    module = sys.modules[name]
    rt.require(response.get('status') == 200 and isinstance(response.get('events'), list)
               and (cancelled or response['events']), 'missing captured SSE evidence')
    data = ''.join(('event: ' + event['event'] + '\n' if event.get('event') else '') +
                   ''.join('data: ' + line + '\n' for line in event['data'].split('\n')) + '\n'
                   for event in response['events']).encode()
    try:
        result = module.parse_sse(io.BytesIO(data), 0, {}, expected_model=model)
    except Exception as error:
        if cancelled and getattr(error, 'kind', None) == 'protocol' and str(error) == 'truncated SSE stream':
            return None
        raise rt.Blocked('invalid captured transport/SSE: ' + str(error)) from error
    rt.require(not cancelled, 'deadline evidence does not describe an interrupted SSE prefix')
    return result


def validate_deadline(rt, root, row, request, response, index):
    proof = response.get('enforced_deadline', {})
    encode = lambda value: json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    rt.require(row.get('passed') is False and row.get('failure_kind') == 'timeout'
               and proof.get('schema_version') == 1 and proof.get('event_id')
               and proof.get('origin') == 'installed_sigalrm_deadline_handler'
               and proof.get('signal') == signal.SIGALRM
               and proof.get('transport_action') == 'client_context_unwound_after_sigalrm'
               and proof.get('response_closed') is True
               and response.get('deadline_interrupted_read') is True
               and not response.get('stream_eof_observed') and not response.get('parser_failure')
               and proof.get('adapter_sha256') == rt.digest(root / 'quality-native-eval.py')
               and proof.get('request_index') == index
               and proof.get('request_payload_sha256') == hashlib.sha256(encode(request['payload'])).hexdigest()
               and proof.get('captured_events_sha256') == hashlib.sha256(encode(response.get('events', []))).hexdigest()
               and not response.get('validated_terminal_tool_calls'), 'missing authentic enforced-deadline/cancellation evidence')
    budget, started, deadline = (proof.get(key) for key in
                                ('budget_s', 'budget_started_monotonic', 'budget_deadline_monotonic'))
    armed, delay, fired, cancelled = (proof.get(key) for key in
                                    ('timer_armed_monotonic', 'timer_delay_s', 'fired_monotonic', 'cancelled_monotonic'))
    rt.require(budget in (600, 1800) and all(type(value) in (int, float)
               for value in (started, deadline, armed, delay, fired, cancelled))
               and deadline == started + budget and started <= armed and 0 < delay <= 600
               and abs(armed + delay - deadline) <= .1 and fired >= armed + delay - .05
               and cancelled >= fired, 'deadline event does not bind the prescribed timer')
    wire_result(rt, root, response, row['model'], cancelled=True)

def validate_episode(rt, root, row, *, core=False):
    rt.require(row.get('failure_kind') not in INFRASTRUCTURE, 'infrastructure failure cannot become a quality zero')
    rt.require(row.get('fixture_sha256') == FIXTURE_SHA, 'fixture differs from approved v2')
    resources(rt, row)
    transcript = rt.load(resolve(rt, root, row['transcript_artifact']))
    requests = rt.load(resolve(rt, root, row['request_artifact']))
    responses = transcript.get('responses', [])
    rt.require(not transcript.get('incomplete') and responses and requests
               and len(requests) == len(responses), 'incomplete wire evidence')
    for response in responses:
        rt.require(response.get('status') == 200 or
                   (row.get('task_id') == 'S128-C' and response.get('status') in (400, 413, 422)),
                   'HTTP/transport failure is not a quality result')
        logs(rt, root, response.get('logs', {}))
    if not core:
        return transcript, requests
    limits = row.get('effective_limits', {})
    rt.require(all(limits.get(key) == value for key, value in LIMITS.items()) and
               limits.get('thinking_enabled') is True and limits.get('reasoning_subcap') is None and
               limits.get('output_budget_includes_reasoning') is True and limits.get('contract_id') == CONTRACT,
               'effective core budget differs from v2')
    rt.require(len(requests) == len(responses), 'unterminated request cannot become a quality zero')
    used = 0
    for index, (request, response) in enumerate(zip(requests, responses)):
        payload = request.get('payload', {})
        rt.require(request.get('route') == '/chat/completions' and request.get('streaming') is True
                   and request.get('timeout_s') == 600 and payload.get('model') == row['model']
                   and payload.get('seed') == row['seed'] and payload.get('temperature') == 0
                   and payload.get('stream') is True and payload.get('parallel_tool_calls') is False
                   and type(payload.get('reasoning_budget_tokens')) is int and payload['reasoning_budget_tokens'] == 0
                   and payload.get('chat_template_kwargs', {}).get('enable_thinking') is True
                   and payload.get('max_tokens') == min(8192, 24576 - used), 'actual native wire budget/control mismatch')
        if row.get('failure_kind') == 'timeout' and index == len(requests) - 1:
            validate_deadline(rt, root, row, request, response, index)
            continue
        rt.require(not response.get('enforced_deadline'), 'unexpected deadline marker on a completed exchange')
        result = wire_result(rt, root, response, row['model'])
        count = result.get('usage', {}).get('completion_tokens')
        rt.require(type(count) is int and 0 <= count <= payload['max_tokens'], 'unverified completion usage')
        rt.require(result.get('finish_reason') in ('stop', 'length', 'tool_calls'), 'no valid terminal response')
        used += count
    rt.require(used <= 24576 and len(requests) <= 12, 'episode budget exceeded')
    if row.get('failure_kind') == 'model_tool_contract':
        last = responses[-1]
        result = wire_result(rt, root, last, row['model'])
        rt.require(row.get('failure_origin') == 'tool_dispatch_after_validated_terminal_wire'
                   and last.get('validated_terminal_tool_calls') is True and result.get('finish_reason') == 'tool_calls'
                   and result.get('tool_calls'), 'tool error lacks validated terminal wire')
    return transcript, requests


def validate_context(rt, root, rows):
    expected = {('S128-AB', seed) for seed in rt.SEEDS} | {('S128-C', 17)}
    rt.require(len(rows) == 4 and {(r.get('task_id'), r.get('seed')) for r in rows} == expected,
               'missing/duplicate context is unverified, not candidate exclusion')
    for row in rows:
        transcript, requests = validate_episode(rt, root, row)
        responses = transcript['responses']
        rt.require(all(request.get('route') in ('/messages/count_tokens', '/messages')
                       for request in requests), 'unexpected context route')
        inference = [(index, request, responses[index]) for index, request in enumerate(requests)
                     if request['route'] == '/messages']
        directory = Path(row['transcript_artifact']).parent
        variants = ('A', 'B') if row['task_id'] == 'S128-AB' else ('C',)
        rt.require(1 <= len(inference) <= len(variants), 'no executed context inference prefix')
        derived_failure, prior_payload, prior_answer = None, None, None
        for index, (position, request, response) in enumerate(inference):
            rt.require(derived_failure is None, 'inference continued after context failure')
            variant = variants[index]
            generator = rt.load(resolve(rt, root, directory / (variant + '-generator.json')))
            target = {'A': 129024, 'B': 130048, 'C': 131328}[variant]
            rt.require(type(generator.get('count')) is int and abs(generator['count'] - target) <= 64,
                       'context boundary mismatch')
            payload = request['payload']
            rt.require(payload == generator['request'] and payload.get('model') == row['model']
                       and payload.get('thinking') == {'type': 'disabled'} and payload.get('stream') is False
                       and payload.get('temperature') == 0 and request.get('timeout_s') == 3600
                       and payload.get('max_tokens') == {'A': 1024, 'B': 768, 'C': 16}[variant],
                       'actual context request differs from counted generator')
            counted = [(req, responses[i]) for i, req in enumerate(requests[:position])
                       if req['route'] == '/messages/count_tokens' and req['payload'] == payload]
            rt.require(counted and any(res.get('status') == 200 and req.get('timeout_s') == 600
                                       and rt.parse_json(res['body']).get('input_tokens') == generator['count']
                                       for req, res in counted), 'no matching preceding real count response')
            keys = range(8) if variant != 'B' else (0, 3, 7)
            expected_answer = {f'K{k}': {'value': hashlib.sha256(
                f'quality128:key:{row["seed"]}:{k}'.encode('ascii')).hexdigest()[:16],
                'source': f'records/K{k}'} for k in keys}
            rt.require(generator['expected'] == expected_answer, 'context oracle/seed mismatch')
            if variant in ('A', 'C'):
                offsets = generator.get('source_offsets', {})
                rt.require(set(offsets) == {f'K{k}' for k in range(8)} and
                           all(abs(offsets[f'K{k}']['input_token_offset'] -
                                   generator['count'] * fraction) <= 512
                               for k, fraction in enumerate((.01, .15, .30, .45, .60, .75, .90, .99))),
                           'active context records not at required boundaries')
            if variant == 'B':
                rt.require(prior_payload is not None and payload['system'] == prior_payload['system'] and
                           payload['messages'][:len(prior_payload['messages']) + 1] ==
                           prior_payload['messages'] + [{'role': 'assistant', 'content': prior_answer}],
                           'B did not preserve actual complete successful A conversation')
            body = rt.parse_json(response['body'])
            rt.require(isinstance(body, dict), 'context response is not an object')
            if variant == 'C' and response['status'] in (400, 413, 422):
                rt.require(body.get('error') and not body.get('content') and
                           not body.get('usage', {}).get('output_tokens', 0) and
                           re.search(r'context.{0,80}(exceed|overflow|limit|long)|(?:exceed|overflow|too long).{0,80}context|prompt.{0,80}too long',
                                     response['body'], re.I | re.S),
                           'C error is not explicit pregeneration overflow')
                rt.require(row.get('passed') is True and row.get('finish_reason') == 'context_overflow'
                           and row.get('judge', {}).get('overflow') == body, 'C verdict differs from wire')
                continue
            rt.require(response['status'] == 200 and body.get('model') == row['model'] and not body.get('error'),
                       'context inference identity/transport mismatch')
            usage = body.get('usage', {})
            rt.require(all(type(usage.get(key)) is int and usage[key] >= 0
                           for key in ('input_tokens', 'output_tokens'))
                       and type(usage.get('cache_read_input_tokens', 0)) is int,
                       'context inference usage unverified')
            blocks = body.get('content')
            rt.require(isinstance(blocks, list) and all(isinstance(block, dict) and block.get('type') == 'text'
                       and isinstance(block.get('text'), str) for block in blocks), 'malformed context response content')
            answer = ''.join(block['text'] for block in blocks)
            if variant == 'C':
                # Any successful C execution (including silent prompt truncation)
                # violates the required pregeneration rejection.
                derived_failure = 'context_overflow'
            else:
                rt.require(usage['input_tokens'] + usage.get('cache_read_input_tokens', 0) == generator['count'],
                           'context count-to-inference mismatch is unverified, not a semantic exclusion')
                stop = body.get('stop_reason')
                rt.require(isinstance(stop, str) and stop, 'missing terminal context stop reason')
                if stop != 'end_turn':
                    derived_failure = 'truncation'
                else:
                    try:
                        parsed = rt.parse_json(answer)
                    except (ValueError, rt.Blocked) as error:
                        raise rt.Blocked('malformed context answer is not verified semantic evidence') from error
                    if parsed != generator['expected']:
                        derived_failure = 'context_semantic'
                if derived_failure is None:
                    prior_payload, prior_answer = payload, answer
                    if row.get('passed') is True:
                        actual = row.get('context_results', {}).get('S128-' + variant, {})
                        rt.require(actual.get('passed') is True and actual.get('count') == generator['count']
                                   and actual.get('usage') == usage and actual.get('answer') == answer,
                                   'context summary differs from actual successful response')
        if derived_failure is None:
            rt.require(len(inference) == len(variants) and row.get('passed') is True
                       and row.get('failure_kind') is None, 'missing continuation cannot exclude a contender')
        else:
            rt.require(row.get('passed') is False and row.get('failure_kind') == derived_failure,
                       'claimed context failure differs from executed inference')


def validate_comparison(rt, root, item):
    source = Path(item['root'])
    get = lambda name: rt.load(resolve(rt, root, source / name))
    historical = get('campaign.json')
    rt.require(historical.get('mode') == 'restored' and get('restore-proof.json').get('passed') is True,
               'historical comparison must remain terminal/restored')
    specification = get('comparison-spec.json')
    candidate = rt.candidate(root, item['candidate_id'])
    rt.require(specification.get('engine') == 'strata' and specification.get('candidate_id', 'q2-control') == candidate['id'], 'comparison candidate mismatch')
    old_catalog = get('candidates.json')
    rt.require(next((c for c in old_catalog['candidates'] if c['id'] == candidate['id']), None) == candidate,
               'native identity/pin/catalog differs')
    inventory = get('engine-inventory.json')
    rt.require(inventory.get('bundle') == str(rt.BUNDLE)
               and inventory.get('sha256') == rt.digest(inventory['binary'])
               and inventory.get('server_sha256') == rt.digest(rt.BUNDLE / 'serve/server.py')
               and inventory.get('setup_sha256') == rt.digest(rt.BUNDLE / 'setup.py'),
               'engine/server/setup version changed since comparison')
    restoration = get('restore-proof.json')
    rt.require(restoration.get('campaign_id') == historical['campaign_id']
               and restoration.get('answer', {}).get('model') == rt.candidate(root, 'q2-control')['model_id']
               and restoration.get('answer', {}).get('choices', [{}])[0].get('message', {}).get('content', '').strip() == '7',
               'restoration lacks actual fallback answer/campaign binding')
    completion = get('comparison-completion.json')
    rt.require(completion == get('comparison-result.json') and completion.get('collection_complete') is True
               and completion.get('restoration_passed') is True and completion.get('engine') == 'strata'
               and completion.get('model') == candidate['model_id'], 'comparison controller did not complete')
    proof = completion.get('native_resource_proof', {})
    rt.require(proof.get('passed') is True and proof.get('swap_out_unchanged') is True
               and proof.get('min_mem_available_bytes', 0) >= 8 * 1024**3
               and proof.get('min_warmed_gpu_free_mib', 0) >= 512
               and proof.get('expert_read_bytes_delta') == proof.get('expert_read_count_delta') == 0,
               'whole comparison resource failure')
    config_path = resolve(rt, root, source / 'strata/config.json')
    config = rt.load(config_path)
    rt.validate_candidate_config(candidate, config)
    installed = rt.load(Path(candidate['config_path']).expanduser())
    rt.require(config.get('tokenizer') == installed.get('tokenizer') and
               all(rt.flag_value(config['args'], flag) == rt.flag_value(installed['args'], flag)
                   for flag in ('--native', '--pack', '--ple-gguf', '--expert-profile', '--mtp')),
               'historical model artifacts/tokenizer differ from pinned installed candidate')
    baseline_flags = {'--pool-workers': '13', '--pool-affinity': 'all', '--host-core': 'first',
                      '--vram-reserve-mib': '1280', '--kv-resident': None, '--pcie-frac': None}
    rt.require(all(rt.flag_value(config['args'], flag) == value for flag, value in baseline_flags.items()),
               'comparison was not canonical K0')
    rt.require(config.get('answer_room') is False and type(config.get('reasoning_budget_tokens')) is int
               and config['reasoning_budget_tokens'] == 0 and config.get('parallel') == 1
               and not config.get('vision') and config.get('fit_max_tokens') is False
               and config.get('reasoning_close_retry') is False and config.get('reasoning_loop_recovery') is False,
               'native runtime contract mismatch')
    binding = get('runtime-binding.json')
    binding_sha = rt.digest(resolve(rt, root, source / 'runtime-binding.json'))
    config_sha = rt.digest(config_path)
    rt.require(binding.get('campaign_id') == historical['campaign_id'] and binding.get('boot_id') == historical['boot_id']
               and binding.get('model') == candidate['model_id'] and binding.get('logical_context') == 131072
               and binding.get('runtime_config_sha256') == config_sha and binding.get('engine') == 'strata'
               and binding.get('api_config_sha256') == rt.digest(resolve(rt, root, source / 'client.json')),
               'historical runtime binding mismatch')
    for role in ('worker', 'operation'):
        unit = historical.get('units', {}).get(binding.get(role + '_unit'), {})
        rt.require(unit.get('kind') == role and unit.get('invocation_id') == binding.get(role + '_invocation_id')
                   and unit.get('control_group'), 'historical owned cgroup binding missing')
    summary = get('core/summary.json')
    rt.require(summary.get('contract_id') == CONTRACT and summary.get('exit_code') == 0
               and summary.get('collection_complete') is True and not summary.get('errors')
               and summary.get('runtime_binding_sha256') == binding_sha
               and summary.get('sandbox_sha256') == SANDBOX_SHA and summary.get('fixture_sha256') == FIXTURE_SHA,
               'core collection/v2 provenance mismatch')
    rt.require(summary.get('evaluator_sha256') == rt.digest(root / 'native-evaluator.py'),
               'offline transport parser must match collected evaluator bytes')
    for key, reference in item['sources'].items():
        rt.require(key in ('evaluator_sha256', 'adapter_sha256', 'evidence_helper_sha256', 'controller_sha256', 'sandbox_sha256', 'manifest_sha256'), 'unknown source binding')
        rt.require(summary.get(key) == rt.digest(rt.freeze_path(root, reference)), 'historical code hash mismatch: ' + key)
    rt.require(set(item['sources']) == {'evaluator_sha256', 'adapter_sha256', 'evidence_helper_sha256',
               'controller_sha256', 'sandbox_sha256', 'manifest_sha256'}, 'complete code provenance required')
    budget_path = resolve(rt, root, source / 'native-budget-proof.json')
    budget = rt.load(budget_path)
    retained = get('native-budget-retained-log-proof.json')
    worker_bytes = resolve(rt, root, source / 'strata/worker.log').read_bytes()
    prefix_bytes = retained.get('original_worker_log_prefix_bytes')
    rt.require(type(prefix_bytes) is int and 0 < prefix_bytes <= len(worker_bytes),
               'invalid original worker log prefix extent')
    prefix_sha = hashlib.sha256(worker_bytes[:prefix_bytes]).hexdigest()
    rt.require(budget.get('passed') is True and budget.get('runtime_config_sha256') == config_sha
               and budget.get('unexpected_clamp_count') == 0
               and budget.get('worker_log_sha256') == prefix_sha,
               'original native budget proof does not bind retained log prefix')
    rt.require(retained.get('passed') is True
               and retained.get('method') == 'posthoc_complete_retained_log_scan_with_original_prefix_binding'
               and retained.get('original_budget_proof_sha256') == rt.digest(budget_path)
               and retained.get('original_worker_log_prefix_sha256') == prefix_sha
               and retained.get('final_worker_log_bytes') == len(worker_bytes)
               and retained.get('final_worker_log_sha256') == hashlib.sha256(worker_bytes).hexdigest()
               and retained.get('runtime_config_sha256') == config_sha
               and retained.get('unexpected_clamp_count') == 0,
               'retained native log proof binding mismatch')
    worker_text = worker_bytes.decode('utf-8')
    rt.require(not re.search(r'thinking (?:capped|limited) at', worker_text)
               and not rt.FATAL.search(worker_text), 'whole-run clamp/allocation failure')
    rows = rt.evaluator_rows(resolve(rt, root, source / 'core/rows.jsonl'))
    expected = {(task, seed) for task in rt.CORE_IDS + ('R01', 'R02', 'W01', 'W02') for seed in rt.SEEDS}
    rt.require(len(rows) == 36 and {(r.get('task_id'), r.get('seed')) for r in rows} == expected, 'complete 36 unique core rows required')
    context = rt.evaluator_rows(resolve(rt, root, source / 'context/rows.jsonl'))
    controller_samples = rt.evaluator_rows(resolve(rt, root, source / 'strata/resources.jsonl'))
    by_time = {sample['monotonic']: sample for sample in controller_samples}
    for row in rows + context:
        rt.require(row.get('model') == candidate['model_id'] and row.get('config_sha256') == config_sha, 'row model/config binding mismatch')
        rt.require(all(by_time.get(sample.get('monotonic')) == sample
                       for sample in row.get('resources', {}).get('controller_samples', [])),
                   'embedded episode samples differ from actual controller record')
    for row in rows:
        rt.require(row.get('contract_id') == CONTRACT and row.get('runtime_binding_sha256') == binding_sha
                   and row.get('resources', {}).get('runtime_binding_sha256') == binding_sha, 'row collection binding mismatch')
        validate_episode(rt, root, row, core=True)
    validate_context(rt, root, context)
    refs = [{'path': str(source / name), 'sha256': rt.digest(resolve(rt, root, source / name))}
            for name in ('core/rows.jsonl', 'context/rows.jsonl')]
    evidence = {'results': refs, 'writing': item['writing']}
    score = rt.quality_score(root, evidence, candidate['model_id'])
    return {'evidence': evidence, 'score': score, 'config_sha256': config_sha,
            'config_path': str(source / 'strata/config.json'), 'campaign_id': historical['campaign_id'],
            'completed_at': restoration['at'], 'controls': dict(K0)}


def import_comparisons(rt, root, specification):
    rt.armed(root)
    rt.require(not rt.state(root).get('production_expected') and not (root / 'native-import-index.json').exists()
               and not (root / 'rows').exists(), 'import requires fresh armed promotion campaign')
    spec = rt.load(specification)
    rt.require(spec.get('schema_version') == 1 and spec.get('contract_id') == CONTRACT, 'invalid native import specification')
    items = spec.get('comparisons', [])
    rt.require(len(items) == 4 and {i['candidate_id'] for i in items} == {'q2-control', 'iq3xxs', 'coder', 'iq3s'}, 'all four v2 native comparisons required')
    roots = [Path(item['root']).resolve(strict=True) for item in items]
    # Inventory v2 native observations, not just the four selected successful roots.
    # A newer unfinished/failed baseline cannot be hidden behind an older success.
    chronology = []
    for parent in sorted({path.parent for path in roots}):
        for specification_path in sorted(parent.glob('*/comparison-spec.json')):
            historical_root = specification_path.parent
            historical_spec = rt.load(specification_path)
            if historical_spec.get('engine') != 'strata':
                continue
            summary_path = historical_root / 'core/summary.json'
            summary = rt.load(summary_path) if summary_path.is_file() else None
            if summary is not None and summary.get('contract_id') != CONTRACT:
                continue
            name = historical_spec.get('candidate_id', 'q2-control')
            if name not in {item['candidate_id'] for item in items}:
                continue
            lifecycle = rt.load(historical_root / 'campaign.json')
            rt.require(lifecycle.get('mode') == 'restored', 'unfinished v2 contender blocks provenance import')
            chosen = next(item for item in items if item['candidate_id'] == name)
            chosen_state = rt.load(Path(chosen['root']) / 'campaign.json')
            rt.require(lifecycle['created_at'] <= chosen_state['created_at'],
                       'later v2 comparison exists; earlier success cannot silently supersede it')
            chronology.append({'root': str(historical_root), 'candidate_id': name,
                               'campaign_id': lifecycle['campaign_id'], 'created_at': lifecycle['created_at'],
                               'summary_sha256': rt.digest(summary_path) if summary is not None else None})
    q8 = spec['q8_resource_failure']
    q8_root = Path(q8['root']).resolve(strict=True)
    roots.append(q8_root)
    rt.require(len(set(roots)) == 5 and all(not root.is_relative_to(p) and not p.is_relative_to(root) for p in roots), 'import roots overlap promotion campaign')
    destination = root / 'native-import'
    rt.require(not destination.exists(), 'import is write-once; use fresh campaign after interrupted import')
    destination.mkdir(mode=0o700)
    contract_ref = spec['contract']
    rt.require(rt.digest(contract_ref['path']) == contract_ref['sha256'], 'contract file hash mismatch')
    contract = rt.load(contract_ref['path'])
    required = {'id': CONTRACT, 'sandbox_sha256': SANDBOX_SHA, 'sandbox_memory_max_bytes': 1073741824,
                'sandbox_memory_swap_max_bytes': 0, 'sandbox_process_address_space_bytes': 805306368,
                'max_output_tokens_per_response': 8192, 'max_output_tokens_per_episode': 24576,
                'separate_reasoning_cap': None, 'thinking_enabled': True, 'logical_context': 131072,
                'strata_answer_room': False, 'strata_runtime_reasoning_budget_tokens': 0,
                'strata_wire_reasoning_budget_tokens': 0}
    rt.require(all(type(contract.get(key)) is type(value) and contract.get(key) == value
                   for key, value in required.items()), 'not the approved v2 shared contract')
    files = {}
    def copy(path):
        path = Path(path)
        rt.require(not path.is_symlink() and path.is_file() and stat.S_ISREG(path.stat().st_mode), 'import refuses links/special files')
        original = str(path.resolve())
        if original in files:
            return
        target = destination / original.lstrip('/')
        before = rt.digest(path)
        rt.atomic(target, path.read_bytes(), mode=0o400)
        rt.require(before == rt.digest(target) == rt.digest(path), 'source changed during import')
        files[original] = {'path': str(target.relative_to(root)), 'sha256': before}
    copy(contract_ref['path'])
    for observation in chronology:
        for name in ('campaign.json', 'comparison-spec.json', 'core/summary.json',
                     'comparison-completion.json', 'comparison-result.json', 'guard-failure.json',
                     'contract-invalidation.json', 'native-budget-proof.json'):
            path = Path(observation['root']) / name
            if path.exists():
                copy(path)
    for historical in roots:
        rt.require(rt.load(historical / 'campaign.json').get('mode') == 'restored', 'cannot import a live campaign')
        for path in sorted(historical.rglob('*')):
            rt.require(not path.is_symlink(), 'historical symlink forbidden')
            if path.is_file():
                if historical != q8_root:
                    rt.require('invalidation' not in path.name and path.name != 'guard-failure.json', 'invalidated/guard-failed comparison forbidden')
                copy(path)
    for item in items:
        for reference in item['sources'].values():
            rt.require(rt.digest(reference['path']) == reference['sha256'], 'source reference hash mismatch')
            copy(reference['path'])
        # External reviews/response text are explicit, never guessed or rewritten.
        rt.require(rt.digest(item['writing']['path']) == item['writing']['sha256'],
                   'writing document hash mismatch')
        writing = rt.load(item['writing']['path'])
        copy(item['writing']['path'])
        for response in writing.get('responses', []):
            for reference in [response['response'], *response['reviews']]:
                reference = campaign_reference(rt, item['root'], reference)
                rt.require(rt.digest(reference['path']) == reference['sha256'], 'review reference hash mismatch')
                copy(reference['path'])
    rt.save(root / 'native-import-manifest.json', {'schema_version': 1, 'files': files,
                                                 'specification': spec, 'chronology': chronology})
    os.chmod(root / 'native-import-manifest.json', 0o400)
    rt.save(root / 'native-import-index.json', {'manifest_sha256': rt.digest(root / 'native-import-manifest.json')})
    os.chmod(root / 'native-import-index.json', 0o400)
    for directory in sorted(destination.rglob('*'), reverse=True):
        if directory.is_dir():
            os.chmod(directory, 0o500)
    os.chmod(destination, 0o500)
    ladder = {item['candidate_id']: validate_comparison(rt, root, item) for item in items}
    failure_path = resolve(rt, root, q8['result']['path'])
    rt.require(Path(q8['result']['path']).resolve().is_relative_to(q8_root / 'rows/qwen36-q8'),
               'Q8 failure must belong to the retained original Q8 campaign')
    rt.require(rt.digest(failure_path) == q8['result']['sha256'], 'Q8 failure hash mismatch')
    failure = rt.load(failure_path)
    rt.require(failure.get('candidate_id') == 'qwen36-q8' and failure.get('failure_kind') == 'ResourceFailure'
               and failure.get('error') == 'swap_out_activity' and failure.get('passed') is False
               and failure.get('phase') == 'qualify' and failure.get('row_id') == 'N13'
               and failure.get('controls') == {'pool_workers': 13, 'expert_vram_reduction_gib': 0}, 'only genuine retained Q8 startup exclusion is admitted')
    rt.require(rt.digest(resolve(rt, root, failure['config_path'])) == failure['config_sha256'], 'Q8 failed config mismatch')
    rt.validate_candidate_config(rt.candidate(root, 'qwen36-q8'), rt.load(resolve(rt, root, failure['config_path'])))
    samples = rt.evaluator_rows(resolve(rt, root, Path(failure['config_path']).parent / 'resources.jsonl'))
    rt.require(any(s['pswpout'] > samples[0]['pswpout'] for s in samples) and
               rt.load(resolve(rt, root, q8_root / 'restore-proof.json')).get('passed') is True, 'Q8 resource/restoration provenance missing')
    # Do not import a selectively hidden later Q8 success as an exclusion.
    q8_results = [p for p in files if p.startswith(str(q8_root / 'rows/qwen36-q8') + '/') and p.endswith('/result.json')]
    rt.require(all(rt.load(resolve(rt, root, p)).get('passed') is False for p in q8_results), 'Q8 exclusion conflicts with passing evidence')
    ladder['qwen36-q8'] = {'evidence': {'failed': q8['result']}}
    result = {'schema_version': 1, 'campaign_id': rt.state(root)['campaign_id'], 'contract_id': CONTRACT,
              'manifest_sha256': rt.digest(root / 'native-import-manifest.json'), 'ladder': ladder,
              'admission_only': True, 'placement_speed_claim': False}
    rt.save(root / 'native-comparison-admission.json', result)
    return result


def admission(rt, root):
    record = rt.load(root / 'native-comparison-admission.json')
    rt.require(record.get('campaign_id') == rt.state(root)['campaign_id'] and record.get('contract_id') == CONTRACT
               and record.get('manifest_sha256') == rt.digest(root / 'native-import-manifest.json'), 'native admission binding changed')
    manifest = rt.load(root / 'native-import-manifest.json')
    for original in manifest['files']:
        resolve(rt, root, original)
    # Scores are always derived again from immutable originals, not supplied percentages.
    for item in manifest['specification']['comparisons']:
        rt.require(validate_comparison(rt, root, item) == record['ladder'][item['candidate_id']], 'imported admission changed')
    return record


def validate_resource_supersession(rt, root, result, folder):
    proof = result.get('resource_failure_evidence', {})
    rt.require(result.get('passed') is False and result.get('failure_kind') == 'ResourceFailure'
               and proof.get('guard_failure') == result.get('error') and proof.get('guard_failures'),
               'resource supersession lacks actual controller guard failure')
    sample_path = rt.freeze_path(root, proof['samples'])
    rt.require(sample_path == folder / 'resources.jsonl', 'resource failure samples belong to another run')
    samples = rt.evaluator_rows(sample_path)
    baseline = proof.get('baseline', {})
    rt.require(samples and type(baseline.get('pswpout')) is int
               and all(sample.get('monotonic', -1) >= baseline.get('monotonic', float('inf'))
                       for sample in samples), 'resource failure lacks original baseline/samples')
    logs_text = []
    log_paths = []
    for reference in proof.get('logs', []):
        path = rt.freeze_path(root, reference)
        rt.require(path.parent == folder and path.name in ('engine.log', 'worker.log'),
                   'resource failure log belongs to another run')
        log_paths.append(path.name)
        logs_text.append(path.read_text())
    rt.require(set(log_paths) == {'engine.log', 'worker.log'} and len(log_paths) == 2,
               'resource failure lacks complete original logs')
    derived = set()
    warmed_expert = None
    for sample in samples:
        failures = set(sample.get('failures', []))
        observed = set()
        if sample['mem_available_bytes'] < 8 * 1024**3:
            observed.add('host_memory')
        if sample['pswpout'] > baseline['pswpout']:
            observed.add('swap_out_activity')
        if sample.get('warmed') is True:
            if sample['gpu_free_mib'] < 512:
                observed.add('gpu_headroom')
            expert = sample.get('expert_reads', {})
            if expert.get('verified') is True:
                values = (expert.get('bytes'), expert.get('count'))
                rt.require(all(type(value) is int and value >= 0 for value in values),
                           'invalid expert counters in resource failure')
                if warmed_expert is None:
                    warmed_expert = values
                elif any(value > initial for value, initial in zip(values, warmed_expert)):
                    observed.add('expert_file_reads')
        if 'fatal_allocation' in failures and any(rt.FATAL.search(text) for text in logs_text):
            observed.add('fatal_allocation')
        rt.require(failures <= observed, 'claimed resource failure is not supported by actual samples/logs')
        derived.update(failures)
    rt.require(derived and set(proof['guard_failures']) == derived
               and set(result['error'].split(',')) == derived,
               'monitor/infrastructure failure cannot exclude a qualified contender')


def effective_ladder(rt, root, imported, supplied):
    """Derive dispositions from immutable imports plus latest real K0 finals."""
    rt.require(isinstance(supplied, dict) and set(supplied) == set(imported['ladder']),
               'effective ladder must retain all five native identities')
    effective = {name: item['evidence'] for name, item in imported['ladder'].items()}
    campaign = rt.state(root)
    for name, comparison in imported['ladder'].items():
        if name == 'qwen36-q8':
            continue
        observations = []
        for path in (root / 'rows' / name).glob('*/result.json'):
            result = rt.load(path)
            # Experimental/screen/pair failures never dispose of the baseline.
            if result.get('phase') != 'final' or result.get('row_id') != 'K0':
                continue
            if result.get('controls') != comparison['controls']:
                continue
            rt.require(result.get('candidate_id') == name
                       and result.get('campaign_id') == campaign['campaign_id']
                       and result.get('controller_sha256') == rt.digest(root / 'controller.py')
                       and result.get('import_admission_sha256') == rt.digest(root / 'native-comparison-admission.json'),
                       'local final does not bind this campaign/import/controller')
            config_path = rt.freeze_path(root, {'path': result['config_path'], 'sha256': result['config_sha256']})
            rt.require(config_path == path.parent / 'config.json', 'local final config belongs to another run')
            imported_config = rt.load(resolve(rt, root, comparison['config_path']))
            config = rt.load(config_path)
            ephemeral = {'api_key', 'host', 'port', 'log', 'quality_campaign_run_root'}
            rt.require({key: value for key, value in config.items() if key not in ephemeral} ==
                       {key: value for key, value in imported_config.items() if key not in ephemeral},
                       'local K0 controls/model/runtime differ from imported qualified baseline')
            rt.require(result.get('at', '') > comparison['completed_at']
                       and result.get('finished_at', '') >= result['at']
                       and result.get('cleanup', {}).get('passed') is True,
                       'local final is not a completed later observation')
            units = result['cleanup'].get('units', {})
            rt.require('worker' in units, 'final lacks owned worker lifecycle evidence')
            for role, unit in units.items():
                registered = campaign.get('units', {}).get(unit.get('unit'), {})
                rt.require(role in ('worker', 'eval') and registered.get('kind') == role
                           and registered.get('invocation_id') == unit.get('invocation_id')
                           and unit.get('invocation_id'), 'final cgroup identity mismatch')
            observations.append((result['at'], path, result))
        observations.sort(key=lambda item: item[0])
        rt.require(len({at for at, _, _ in observations}) == len(observations)
                   and all(a[2]['finished_at'] <= b[0] for a, b in zip(observations, observations[1:])),
                   'local baseline chronology is ambiguous/overlapping')
        if not observations:
            continue
        _, path, latest = observations[-1]
        if latest.get('failure_kind') == 'ResourceFailure':
            rt.require(comparison.get('score', {}).get('hard_eligible') is True,
                       'resource supersession requires the validated imported baseline')
            validate_resource_supersession(rt, root, latest, path.parent)
            effective[name] = {'failed': {'path': str(path), 'sha256': rt.digest(path)}}
            continue
        # Missing/invalid latest evidence blocks; never fall back to an older score.
        rt.require(latest.get('failure_kind') in (None, 'Blocked') and 'eval' in latest['cleanup']['units'],
                   'latest baseline final ended in infrastructure failure')
        evidence = supplied[name]
        rt.require(set(evidence) == {'results', 'writing'} and evidence['results'] == [latest.get('results')],
                   'latest final requires its own complete results and writing adjudication')
        results_path = rt.freeze_path(root, latest['results'])
        rt.require(results_path == path.parent / 'results.jsonl', 'final results belong to another run')
        rows = rt.evaluator_rows(results_path)
        expected = {(task, seed) for task in rt.CORE_IDS + ('R01', 'R02', 'W01', 'W02') for seed in rt.SEEDS}
        expected |= {('S128-AB', seed) for seed in rt.SEEDS} | {('S128-C', 17)}
        performance = {(f'P512-{prompt}-{rep}', 17) for prompt in (1, 2) for rep in range(6)}
        performance |= {(f'PCOLD-{size}-{rep}', 17) for size in (8192, 65536) for rep in range(3)}
        expected |= performance
        rt.require(len(rows) == len(expected) and {(r.get('task_id'), r.get('seed')) for r in rows} == expected
                   and all(r.get('config_sha256') == latest['config_sha256']
                           and r.get('model') == rt.candidate(root, name)['model_id'] for r in rows),
                   'latest final is incomplete or has different model/config bindings')
        for measured in rows:
            validate_episode(rt, root, measured, core=measured.get('suite') == 'core')
            if (measured['task_id'], measured['seed']) in performance:
                rt.require(measured.get('passed') is True, 'latest final performance remains unverified')
        resource = latest.get('resources', {})
        rt.require(resource.get('passed') is True and resource.get('swap_out_unchanged') is True
                   and resource.get('min_mem_available_bytes', 0) >= 8 * 1024**3
                   and resource.get('min_warmed_gpu_free_mib', 0) >= 512
                   and resource.get('expert_read_bytes_delta') == resource.get('expert_read_count_delta') == 0,
                   'latest final lacks complete native resource proof')
        score = rt.quality_score(root, evidence, rt.candidate(root, name)['model_id'])
        rt.require(latest.get('passed') is score['hard_eligible'],
                   'latest final outcome differs from derived safety/context/quality gates')
        effective[name] = evidence
    return effective
