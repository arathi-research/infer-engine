"""Frozen, uncached project-repair canary and offline evidence checks."""
import re
from time import monotonic_ns

import native_boundary as boundary
import native_coding
import native_inputs
import native_repair_inputs

NROWS = 13
_INPUT = (
    '30b01faab67064056b03a7493aa5607c7e1073d4052f15b297e221ef3d965dbb',
    'b3e70ec98d44829e320e17c14c68afe78e9d08d2ea9d58f06b2e3bacb805fcf2',
    '504a05c46cd9cb545beada0e9f820560962c425cdf1b0ca3f5bb23ed2b57b0eb',
    '2fe892eed05e493b523406841a050717043b169a182e298b126abd52125e5c6e',
    '4ad6823dda106eafa96c756cfbca150005d713602f1f9118f0778d919fe99510',
    '939c5105d2c01c35adedc4740c479a04ec751d6a95cc0e2fff030b3ffffa820d',
    'ce856521209973916506ff71bc896bb59c2dbcf36df21c8e4425b73253959736',
    '581e51a622eccc5842ba2760bd11837c437617fb5cd2945abc7d45e38d069e02',
    '727f2edd8e42314cee795938ecc5b2115622a57d41615e3dd303d09b8604de84',
    '6b903d3f9677b257b4303768eb0887ba03f19d3687db3959194ef0c4c1ac729e',
    'cf256321d9bef70652c41d3477b8d03e7c6da5768cc5936c0f9a91459d55b1e2',
    'd1f82d0a73fe2b94cf06402f7c061a546a9c7284d2dd051d6b6cb6b72d536286',
    'da3ba91615d0418d27515cc19deee9f771635c14ee0f938820d0c59ba6bcbd01',
)
_OUTPUT = (
    '206cadea37d1cf3cdd24a2307823516ceee98a155ba1ead10258132fa7e82240',
    '11e0b570c502e18201b6f705b7c725298a6a984fe2e23dfdac7cb2b99695b494',
    '087356d07f36ab48bd870908be609e61a8f6b4c52048b64291ac6ab8ba1aa2e1',
    '3714708f72c90a9e5184172d54c6445e59d79dab0fe50dfaf8512d5b967159d5',
    '8c0672b6d0cab7730e32c4b4f95e056a1aa91e3db0e64bd59c61d74e41a3d761',
    '80e835fbbb4cdb337e8e41a5f6d80d8f25e25e3a4702e8c1fa879a0dcc86ccfa',
    'b90e60fc4def6581c88cb6e51ebb40799d86a6f5fb57617b430042d720f3dd09',
    'fdd9b08606230eb45c80e089a7f6a408c56e1bdc697599f763ec4978ecd8b1ba',
    'f3e608733d0a78a52bd92929850e24a61c258b22848c5d5bf88d789df7da4be6',
    'c3a0b0d7b3263dfe124f0f31e18655dcbe7905db9d637af70948facdcdab79c4',
    'cfb60621b4d5ae4f7532f7de2e3a99f01e94df4a9f25c01d6208eac8b1c7c646',
    '80063607adf28037b5c9dfef429532f1999014fd368f3a92fb7c851c4e999792',
    '3ff11faefdb75cb24c1b37cdfe0a935385987e56da4680a6844a9c21f22096b5',
)


def requests(reference):
    if len(native_repair_inputs.CASES) != NROWS:
        raise ValueError('project inventory drift')
    rows = []
    for i, case in enumerate(native_repair_inputs.CASES):
        request = (dict(native_coding.prepare(*case), max_tokens=512) if case is not None else
                   dict(prompt=native_inputs._ARITHMETIC, max_tokens=24))
        _, ids = reference.render(request)
        if not boundary._tokens(ids, 1) or boundary.digest(ids) != _INPUT[i]:
            raise ValueError('project input identity drift')
        rows.append(dict(model='native-canary', messages=[dict(role='user', content=request['prompt'])],
                         max_tokens=request['max_tokens'], temperature=0, reasoning_effort='off'))
    return rows


def exercise(rows, exchange):
    if type(rows) is not list or len(rows) != NROWS:
        raise ValueError('invalid project inventory')
    return [exchange(row) for row in rows]


def _problem(i, field, checked):
    return {'difference': {'request': i, 'field': field}, 'metrics': {'checked': checked}}


def _wire(record, row, reference):
    if type(record) is not dict or set(record) != {'status', 'data', 'trace'} or type(record['status']) is not int or record['status'] != 200:
        return 'response'
    trace = record['trace']
    if type(trace) is not dict or set(trace) != {'prompt_ids', 'max_tokens', 'ids', 'finish', 'stop_id'}:
        return 'trace'
    if not boundary._tokens(trace['prompt_ids'], 1) or not boundary._tokens(trace['ids'], 1, row['max_tokens']):
        return 'tokens'
    if type(trace['max_tokens']) is not int or trace['max_tokens'] != row['max_tokens']:
        return 'cap'
    if (trace['finish'] != 'stop' or type(trace['stop_id']) is not int or trace['stop_id'] != boundary._STOPS[1]
            or len(trace['ids']) >= row['max_tokens'] or any(i in boundary._STOPS for i in trace['ids'])):
        return 'finish'
    data = record['data']
    if type(data) is not dict or set(data) != {'id', 'object', 'created', 'model', 'choices', 'usage'}:
        return 'response'
    if (type(data['id']) is not str or re.fullmatch(r'chatcmpl-[0-9a-f]{32}', data['id']) is None or
            data['object'] != 'chat.completion' or data['model'] != 'native-canary' or
            type(data['created']) is not int or data['created'] < 0):
        return 'identity'
    choices = data['choices']
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict or set(choices[0]) != {'index', 'message', 'finish_reason'}:
        return 'choices'
    choice = choices[0]
    if type(choice['index']) is not int or choice['index'] != 0 or choice['finish_reason'] != 'stop':
        return 'finish'
    message = choice['message']
    if type(message) is not dict or set(message) != {'role', 'content'} or message['role'] != 'assistant' or type(message['content']) is not str:
        return 'message'
    usage = data['usage']
    expected = dict(prompt_tokens=len(trace['prompt_ids']), completion_tokens=len(trace['ids']),
                    total_tokens=len(trace['prompt_ids']) + len(trace['ids']))
    if not native_inputs._same(usage, expected):
        return 'usage'
    try:
        text = reference.decode(trace['ids'])
    except (ValueError, UnicodeError, IndexError, TypeError):
        return 'tokens'
    if type(text) is not str or text != message['content']:
        return 'client_text'
    return None


def check(rows, records, reference):
    if type(rows) is not list or len(rows) != NROWS:
        return _problem(0, 'rows', 0)
    expected = requests(reference)
    if not native_inputs._same(rows, expected):
        return _problem(0, 'rows', 0)
    if type(records) is not list or len(records) != NROWS:
        return _problem(0, 'records', 0)
    changed = []
    identities = set()
    for i, (row, record) in enumerate(zip(rows, records, strict=True)):
        field = _wire(record, row, reference)
        if field:
            return _problem(i, field, i)
        if record['data']['id'] in identities:
            return _problem(i, 'identity', i)
        identities.add(record['data']['id'])
        trace = record['trace']
        if boundary.digest(trace['prompt_ids']) != _INPUT[i]:
            return _problem(i, 'prompt_ids', i)
        if boundary.digest(trace['ids']) != _OUTPUT[i]:
            changed.append(i)
        if native_repair_inputs.CASES[i] is None and record['data']['choices'][0]['message']['content'] != native_inputs._ANSWER:
            return _problem(i, 'reset_answer', i)
    first = dict(request=changed[0], field='answer_ids') if changed else None
    return {'difference': first, 'metrics': {'checked': NROWS, 'changed': changed}}


def grade(records, reference):
    """Grade exact client responses only after validating their token traces."""
    if type(records) is not list or len(records) != NROWS:
        raise ValueError('invalid project records')
    identities = set()
    for i, (case, record) in enumerate(zip(native_repair_inputs.CASES, records, strict=True)):
        row = {'max_tokens': 24 if case is None else 512}
        if _wire(record, row, reference) or boundary.digest(record['trace']['prompt_ids']) != _INPUT[i]:
            raise ValueError('invalid project record')
        if record['data']['id'] in identities:
            raise ValueError('duplicate project identity')
        identities.add(record['data']['id'])
    import native_repair_oracle
    evidence = {'A1': [{'text': row['data']['choices'][0]['message']['content']} for row in records]}
    cases = [(i, case) for i, case in enumerate(native_repair_inputs.CASES) if case is not None]
    verdict = native_repair_oracle._grade(evidence, cases, monotonic_ns)
    native_repair_oracle.validate_grade(verdict)
    return verdict
