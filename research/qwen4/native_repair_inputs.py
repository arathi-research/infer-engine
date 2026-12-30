"""Private full-project repair fixture and linked-tokenizer preflight."""
import deep256_project_controls as controls
import native_boundary as boundary
import native_coding as coding
import native_inputs as native
import native_session_inputs as sessions

NROWS, CACHE_MIB = sessions.NROWS, sessions.CACHE_MIB
_REPAIR_CAP = 512
_ALIGNMENT = 8


def _cases(domain):
    return tuple((domain, row.primary.task.name) for row in controls.suites()[domain])


_LIBRARY, _TELEMETRY = _cases('library'), _cases('telemetry')
CASES = (*_LIBRARY, None, *_TELEMETRY)


def _render(request, reference, marker):
    text, ids = reference.render(request)
    if (type(text) is not str or not text or marker in text.lower() or
            marker in request['prompt'].lower() or
            not boundary._tokens(ids, 1, native._CONTEXT - request['max_tokens']) or
            reference.decode(ids) != text):
        raise ValueError('invalid repair chat rendering')
    return text, ids


def _inside_files(project_prefix, ids, cut, reference):
    try:
        text = reference.decode(ids[:cut])
    except UnicodeDecodeError:
        return False  # An aligned token boundary can still split a code point.
    return bool(text) and project_prefix.startswith(text)


def _cut(project_prefix, variants, reference):
    common = 0
    for group in zip(*variants):
        if group.count(group[0]) != len(group):
            break
        common += 1
    # Tokenize the full prompts first. A token may straddle the last file
    # delimiter, so the count from tokenizing a truncated prompt is no bound.
    for cut in range(common - common % _ALIGNMENT, 0, -_ALIGNMENT):
        if _inside_files(project_prefix, variants[0], cut, reference):
            suffixes = {tuple(ids[cut:]) for ids in variants}
            if () in suffixes or len(suffixes) != len(variants):
                raise ValueError('repair token suffixes must be nonempty and distinct')
            return cut
    raise ValueError('no aligned repair prefix inside project files')


def _project_tokens(requests, last, reference, marker):
    footer = f'\n--- END PROJECT FILE: {last} ---\n'
    variants = []
    project_prefix = None
    for request in requests:
        prompt = request['prompt']
        text, ids = _render(request, reference, marker)
        start, end = text.find(prompt), prompt.find(footer)
        if start < 0 or end < 0:
            raise ValueError('missing full project file boundary in repair prompt')
        limit = start + end + len(footer)
        if project_prefix is None:
            project_prefix = text[:limit]
        elif limit != len(project_prefix) or not text.startswith(project_prefix):
            raise ValueError('inconsistent repair project file prefix')
        variants.append(ids)
    return project_prefix, variants


def _project(cases, reference, marker):
    last = next(reversed(controls.files(cases[0][0])))
    requests = [dict(coding.prepare(*case), max_tokens=_REPAIR_CAP) for case in cases]
    project_prefix, variants = _project_tokens(requests, last, reference, marker)
    return requests, variants, _cut(project_prefix, variants, reference)


def _arithmetic(reference, marker):
    request = dict(prompt=native._ARITHMETIC, max_tokens=24)
    _, ids = _render(request, reference, marker)
    return request, ids


class _Panel:
    def __init__(self, marker):
        if not native._hex(marker, 12):
            raise ValueError('invalid repair marker')
        self.marker = marker
        # Bind the inherited marker as scope metadata without exposing it in a prompt.
        self.revision = boundary.digest(marker)
        self.requests = {'A': [], 'B': []}
        self.specs = []

    def add(self, request, ids, a, b, *, share, branch, revision, cut=0):
        row = dict(owner='private', workspace='session', revision=revision, share=share, branch=branch,
                   generation=1, cut=cut, **request)
        self.requests['A'].append(dict(row, op=a))
        self.requests['B'].append(dict(row, op=b))
        self.specs.append(dict(prompt_ids=ids, max_tokens=request['max_tokens']))

    def reset(self, request, ids):
        self.add(request, ids, 'reset', 'reset', share='arithmetic', branch='private-a', revision='original')

    def plan(self):
        return dict(marker=self.marker, requests=self.requests,
                    specs={arm: dict(requests=self.specs) for arm in native.ORDER})


def _build(marker, reference):
    panel = _Panel(marker)

    def project(cases):
        prompts, ids, cut = _project(cases, reference, marker)
        for i, ((domain, name), request, tokens) in enumerate(zip(cases, prompts, ids, strict=True)):
            panel.add(request, tokens, 'split', 'reuse' if i else 'save',
                      cut=cut, share=domain, branch=name, revision=panel.revision)

    project(_LIBRARY)
    panel.reset(*_arithmetic(reference, marker))
    project(_TELEMETRY)
    return panel.plan()


def make_plan(previous, reference):
    """Use the marker only after validating the authenticated #205 diagnostic."""
    sessions.check_plan(previous, reference)
    return _build(previous['marker'], reference)


def check_plan(diagnostic, reference):
    """Rebuild all requests and token specs; the owner authenticates the diagnostic digest."""
    if type(diagnostic) is not dict or not native._same(diagnostic, _build(diagnostic.get('marker'), reference)):
        raise ValueError('repair plan drift')


def preflight(diagnostic, reference, binary, binary_sha, pack):
    """Cross-check full chat renders with the pinned, linked executable before admission."""
    # The rebuild proves both arms' prompts and all four specs are identical:
    # the shared preflight can check their common chat batch only once.
    sessions._preflight(diagnostic, reference, binary, binary_sha, pack, check_plan)
