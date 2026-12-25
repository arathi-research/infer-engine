"""Read finalized historical Qwen4 panels. Never copy free-form receipt text."""
import hashlib
import os
import re
from statistics import median

from campaigns import _ARMS, _decision, _json, _number, _object, _read, EvidenceError


def _get(fd, path):
    return _object(_read(fd, path))


def _restored(fd):
    receipt = _get(fd, 'restored.json')
    if not all(receipt.get(k) for k in ('unit', 'invocation', 'boot')):
        raise EvidenceError('incomplete')


def _bracket(fd, title, names, decision, *, prefix='', epoch=None):
    status = _decision(_get(fd, prefix + decision + '.json'))
    rows = []
    for i, name in enumerate(names):
        doc = _get(fd, prefix + name + '/result.json')
        if doc.get('arm') != name:
            raise EvidenceError('unverified')
        if doc.get('safety_ok') is not True:
            status = 'Blocked'
        elif doc.get('valid') is not True and status != 'Blocked':
            status = 'Invalid recorded decision'
        summary = doc['summary']
        row = {'Experiment': title, 'Preset': '256K', 'Arm': _ARMS[i],
               'Recovery': 'Restored', 'Integrity': 'Unverified',
               'Minimum free VRAM (MiB)': _number(doc.get('gpu_free_min_mib'))}
        if epoch:
            row['Epoch'] = epoch
        for key, label in [('continuation_240k_decode_tps', 'Decode (tok/s)'),
                           ('continuation_240k_wall_s', 'Wall (s)'),
                           ('continuation_240k_ttft_s', 'TTFT (s)'),
                           ('code_decode_tps', 'Code decode (tok/s)'),
                           ('cold_128k_ttft_s', 'Cold 128K TTFT (s)'),
                           ('passed_cases', 'Quality passed'), ('total_cases', 'Quality total')]:
            if key in summary:
                row[label] = _number(summary[key])
        rows.append(row)
    for row in rows:
        row['Decision'] = status
    return rows


def _assisted(fd):
    # The published digest pins source-arm order and the offline grading protocol.
    raw = _read(fd, 'results.json')
    if hashlib.sha256(raw).hexdigest() != '9d97e3964148a23bd2b08b58cbcb6e3bc7c4db7acc658d51c85809891d1cda7b':
        raise EvidenceError('unverified')
    rows = []
    for i, item in enumerate(_json(raw)):
        for variant in ('raw', 'assisted'):
            rows.append({'Epoch': 11, 'Preset': 'Offline', 'Experiment': 'Replay E9' if i < 3 else 'Replay E7',
                         'Comparison': i + 1, 'Arm': _ARMS[i % 3] + ' ' + variant,
                         'Decision': _decision(item) if variant == 'assisted' else 'Reference',
                         'Quality passed': _number(item[variant]), 'Quality total': len(item['tasks']),
                         'Adapter (ms)': _number(item['median_ms']) if variant == 'assisted' else None,
                         'Recovery': 'Offline', 'Integrity': 'SHA-256 verified'})
    return rows


def _tracing(fd):
    decision = _get(fd, 'decision.json')
    rows = []
    for i, arm in enumerate(_ARMS):
        name = f'{i+1:03}-{arm}'
        result = _get(fd, name + '/result.json')
        if result.get('arm') != name or result.get('safety_ok') is not True:
            raise EvidenceError('unverified')
        rows.append({'Epoch': 9, 'Experiment': 'Example tracing', 'Preset': '256K', 'Arm': arm,
                     'Recovery': 'Restored', 'Integrity': 'Unverified', 'Decision': _decision(decision),
                     'Decode (tok/s)': _number(decision['decode_tps'][i]), 'Wall (s)': _number(decision['wall_s'][i]),
                     'Quality passed': _number(decision['solved'][i]), 'Quality total': len(result['holdouts']),
                     'Minimum free VRAM (MiB)': _number(result.get('gpu_free_min_mib'))})
    return rows


def _growth(fd, title, prefix=''):
    if _get(fd, prefix + 'growth-pair.json').get('complete') is not True:
        return []
    rows = []
    for arm in _ARMS:
        result = _get(fd, prefix + arm + '/result.json')
        if result.get('safety_ok') is not True:
            raise EvidenceError('unverified')
        row = {'Experiment': title, 'Preset': '256K', 'Arm': arm, 'Recovery': 'Restored',
               'Integrity': 'Unverified', 'Decision': 'Diagnostic',
               'Minimum free VRAM (MiB)': _number(result.get('gpu_free_min_mib'))}
        for field, column in [('decode_tps', 'Decode (tok/s)'), ('wall_s', 'Wall (s)'), ('ttft_s', 'TTFT (s)')]:
            data = result['metrics']['continuation_240k_' + field]
            if data and all(_number(v) is not None for v in data):
                row[column] = median(data)
        rows.append(row)
    return rows


def _qualification(fd):
    names = os.listdir(fd)
    if len(names) > 10000:
        raise EvidenceError('invalid')
    rows = []
    for i, label in enumerate(('det', 'det-repeat', 'mtp-dec7', 'workers8', 'p-cores')):
        if label + '-decision.json' in names:
            group = [f'{2*i+1:03}-stock-{i}', f'{2*i+2:03}-{label}', f'{2*i+3:03}-stock-{i+1}']
            rows.extend(_bracket(fd, label, group, label + '-decision'))
    for decision in sorted(names):
        match = re.fullmatch(r'(draft-confirm-[12]|fixed-draft-[12]|fixed-vs-stock|adaptive-vs-stock(?:-repeat)?)-decision.json', decision)
        if not match:
            continue
        label = match[1]
        group = sorted(n for n in names if re.fullmatch(r'\d{3}-' + label + r'-(A1|B|A2)', n))
        if [n.split('-')[-1] for n in group] == list(_ARMS):
            rows.extend(_bracket(fd, label, group, label + '-decision'))
    return rows


def historical(fd, kind):
    if kind == 'offline':
        return _assisted(fd)
    _restored(fd)
    if kind == 'panels':
        return (_bracket(fd, 'Request-local vs stock', ['001-stock1', '003-local', '005-stock2'],
                         'stock-decision', epoch=1) +
                _bracket(fd, 'Request-local', ['002-adaptive1', '003-local', '004-adaptive2'],
                         'adaptive-decision', epoch=1))
    if kind == 'guarded':
        return _bracket(fd, 'Exchange cap', ['001-stock1', '002-half', '003-stock2'], 'decision', epoch=3)
    if kind in ('screen', 'repeat', 'attention'):
        title = {'screen': 'Split QSA screen', 'repeat': 'Split QSA repeat', 'attention': 'Attention reuse'}[kind]
        return _bracket(fd, title, ['001-research-A1', '002-research-B', '003-research-A2'],
                        'research-decision', epoch=7 if kind == 'attention' else 5)
    if kind == 'trace':
        return _tracing(fd)
    if kind == 'campaign':
        return _qualification(fd)
    if kind == 'measure':
        return _growth(fd, 'Wave164')
    if kind == 'combined':
        return _growth(fd, 'Wave164 + split')
    if kind == 'routing-prefill':
        return _growth(fd, 'Fixed routing', 'fixed/') + _bracket(
            fd, 'Two-pass prefill', ['001-prefill-A1', '002-prefill-B', '003-prefill-A2'], 'prefill-decision')
    if kind == 'qualification':
        return _bracket(fd, 'Adaptive qualification', ['001-stock1', '002-adaptive', '003-stock2'], 'adaptive-decision')
    if kind == 'full':
        return _bracket(fd, 'Fixed qualification', ['001-stock1', '002-fixed', '003-stock2'], 'decision')
    raise EvidenceError('unsupported')


WORKERS = ('strata-2x128k-opt.json', 'strata-parallel-opt.json', 'strata-4x128k-opt2.json')
_LEVERS = {'L1_batch_mtp': 'Batch MTP', 'L2_fused_batch_kernels': 'Fused batch',
           'L3a_kv_int8': 'KV INT8', 'L3b_kv_q4_0': 'KV Q4_0', 'P2_KV_RESIDENT_16384': 'Resident KV',
           'P3_COALESCE_PREFILL': 'Coalesced prefill', 'R1': 'R1 parking', 'R2': 'R2 prefix',
           'V1a': 'V1a VRAM reserve', 'V1b': 'V1b KV Q4_0'}


def _parallel(title, preset, arm, summary, decision):
    row = {'Experiment': title, 'Preset': preset, 'Arm': arm, 'Integrity': 'Unverified',
           'Recovery': 'Not attested', 'Decision': decision,
           'Minimum free VRAM (MiB)': _number(summary.get('gpu_free_min_mib'))}
    for key in ('agg_4x_decode_tps', 'siblings_4x_agg_decode_tps', 'concurrent_agg_decode_tps'):
        if key in summary:
            row['Decode (tok/s)'] = _number(summary[key])
            break
    for key in ('median_ttft_s', 'turn2_ttft_median_s', 'sibling_ttft_median_s'):
        if key in summary:
            row['TTFT (s)'] = _number(summary[key])
            break
    score = re.fullmatch(r'(\d{1,6})/(\d{1,6})', str(summary.get('scored_4x_cases')))
    if score:
        row['Quality passed'], row['Quality total'] = map(int, score.groups())
    if type(summary.get('scored_coding_ok')) is bool:
        row['Quality correct'] = summary['scored_coding_ok']
    return row


def workers(fd, name):
    data = _get(fd, name)
    if data.get('status') != 'completed':
        return []
    rows = []
    if name == WORKERS[0]:
        groups = [(g['name'], g) for g in data['aba_runs']]
    elif name == WORKERS[1]:
        groups = [(g['lever'], g) for g in data['phase1_2x128k']['levers'] if not g.get('skipped')]
        for item in data['phase2_4x']['candidates']:
            label = item['candidate']
            if label in ('4x64k_k8v4', '4x64k_q4_0', '4x128k_kvr16k'):
                summary = item['summary']
                rows.append(_parallel('4-slot screen', label.split('_')[0], label, summary,
                                      _decision({'passed': summary.get('qualified')})))
    else:
        groups = data['results'].items()
    for label, group in groups:
        if label not in _LEVERS:
            continue
        for arm in _ARMS:
            rows.append(_parallel(_LEVERS[label], '4x128K' if name == WORKERS[2] else '2x128K',
                                  arm, group[arm]['summary'], _decision(group)))
    return rows
