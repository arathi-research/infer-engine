"""Closed comparison brackets and Nano deltas against the verified epoch 63 launch."""

_TUNING = ('cache', 'mtp4', 'ngram')
MODES67 = ('stack', 'stack11', 'reach', 'plainreach', 'expanded')
_ARMS = {
    'tune': ('C1', *_TUNING, 'C2'),
    'match': ('C1', 'qwen', 'C2'),
    'agents': ('C1', 'dual', 'C2'),
    'agents8': ('C1', 'dual', 'C2'),
    **{name: ('C1', name, 'C2') for name in _TUNING},
    'stack': ('C1', 'ngram', 'plus11', 'plus12', 'C2'),
    'stack11': ('C1', 'ngram', 'plus11', 'C2'),
    'reach': ('Q1', 'plus11', 'Q2'),
    'plainreach': ('Q1', 'C1', 'Q2'),
    'expanded': ('Q1', 'C1', 'plus11', 'Q2'),
}
_BASE = {'-np': '1', '-c': '131072', '--moe-cache-mib': '10240', '--spec-type': 'draft-mtp',
         '--spec-draft-n-max': '2', '--spec-draft-sampling': 'greedy', '--temp': '0'}
_SWITCHES = {'--offline', '--no-webui', '--slots', '-cmoe', '--no-context-shift', '--jinja'}
_VALUES = set('''--host --port --alias -m -md -ngl -fit -fa -ctk -ctv -b -ub -t -tb -lm
    --moe-cache-cpu-share --cache-ram --spec-draft-ngl --spec-draft-n-ubatch --seed
    --reasoning-effort --reasoning-budget'''.split()) | _BASE.keys()


def arms(mode):
    if not isinstance(mode, str) or mode not in _ARMS:
        raise ValueError('unknown comparison mode')
    return _ARMS[mode]


def slots(label):
    if label == 'dual':
        return 2
    if any(label in labels for labels in _ARMS.values()):
        return 1
    raise ValueError('unknown comparison arm')


def is_qwen(label):
    return label in ('Q1', 'Q2', 'qwen')


def context(mode, label):
    if label not in arms(mode):
        raise ValueError('unsupported arm for comparison mode')
    return 262144 if mode in MODES67 or is_qwen(label) else 131072


def _positions(args):
    # The runner verifies the launch digest and files. Reject ambiguous edits and
    # already modified inputs here, even when constructing a control.
    if not isinstance(args, list) or not all(isinstance(a, str) and a and a.isprintable()
                                             and '%' not in a and '$' not in a for a in args):
        raise ValueError('invalid Nano arguments')
    positions = {}
    it = enumerate(args)
    for i, flag in it:
        if flag in positions or flag not in _SWITCHES and flag not in _VALUES:
            raise ValueError('unexpected or duplicate Nano option')
        positions[flag] = i + 1
        if flag in _VALUES:
            _, value = next(it, (None, None))
            if value is None or value.startswith('-'):
                raise ValueError('missing Nano option value')
    if any(k not in positions or args[positions[k]] != v for k, v in _BASE.items()):
        raise ValueError('expected unmodified Nano baseline')
    return positions


def variant(args, mode, label):
    if label not in arms(mode) or is_qwen(label):
        raise ValueError('unsupported Nano arm for comparison mode')
    pos = _positions(args)
    result = args.copy()
    env = {}
    if mode in MODES67:
        result[pos['-c']] = str(context(mode, label))
    if mode == 'agents8':
        result[pos['--moe-cache-mib']] = '8192'
    if label == 'dual':
        # Chonk divides the total context between slots.
        result[pos['-np']] = '2'
        result[pos['-c']] = '262144'
    elif label == 'cache':
        result[pos['--moe-cache-mib']] = '12288'
    elif label == 'mtp4':
        result[pos['--spec-draft-n-max']] = '4'
    elif label in ('ngram', 'plus11', 'plus12'):
        result[pos['--spec-type']] = 'ngram-mod,draft-mtp'
        result.extend(('--spec-rs-seq-max', '31', '--spec-ngram-mod-n-max', '31',
                       '--spec-ngram-mod-n-min', '2', '--spec-ngram-mod-n-match', '12'))
        env = dict(LLAMA_SPEC_WIDE_VERIFY='1', LLAMA_SPEC_NGRAM_EXACT='1', LLAMA_SPEC_NGRAM_SCOPE='session',
                   LLAMA_SPEC_VERIFY_BUCKETS='1,2,4,8,16,24,31', LLAMA_SPEC_MTP_BUCKETS='1,2')
        if label in ('plus11', 'plus12'):
            result[pos['--moe-cache-mib']] = {'plus11': '11264', 'plus12': '12288'}[label]
    return result, env
