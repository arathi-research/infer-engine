"""One cold, full-project Qwen4 repair. No generation, retries or feedback here."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import deep256_campaign as campaign
import deep256_panel as panel
from deep256_panel import need
import deep256_prefix_audit as audit
import deep256_project_controls as controls
import deep256_project_costs as costs
import deep256_repairs as repairs
import native_boundary as boundary

CASE = ('library', 'lib_renew_due')
_HERE = Path(__file__).resolve().parent
# Public 164 materialized controls and public 166 deep256_panel.Fixtures digest.
_PROJECT = '74c2e26ee72eda5d37374ac7e0d28e69bba40bc041833640443e19c3597c6616'
_TOKENIZER = 'f7e8a8cbfb234f5750dbfa25afd4dc19e3341533aef4446f60bb646bbd5bf92f'


def _cli(body):
    messages = body.get('messages')
    need(type(messages) is list and len(messages) == 1 and type(messages[0]) is dict,
         'expected one project turn')
    prompt = messages[0].get('content')
    need(type(prompt) is str and prompt and
         panel.digest(body) == panel.digest(panel._body([panel._user(prompt)], campaign.CAP)),
         'unsupported project writer mode')
    return dict(prompt=prompt, max_tokens=campaign.CAP)


def prepare(domain, name):
    """Return one native --requests-file entry, without template framing."""
    need(type(domain) is str and type(name) is str, 'invalid project task')
    return _cli(costs.body(domain, name, 'full'))


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


class Reference:
    """Host only. Supply the pack and Strata source roots, not an inferred data directory."""

    def __init__(self, pack, source):
        directory = Path(pack).resolve() / 'tokenizer'
        terminal = Path(source).resolve() / 'terminal'
        files = [Path(panel.__file__), Path(panel.panel.__file__), terminal / 'tools/strata_tokenizer.py',
                 terminal / 'serve/frontend.py', terminal / 'serve/toolformat.py',
                 *(directory / name for name in ('chat_template.jinja', 'merges.txt', 'vocab.json',
                                                   'token_type.json', 'tokenizer.json'))]
        need(panel.digest([_sha(path) for path in files]) == _TOKENIZER, 'unrecognized tokenizer fixture')
        if 'serve' in sys.modules:
            need(Path(sys.modules['serve'].__file__).resolve().parent == terminal / 'serve',
                 'wrong serve package')
        frontend = panel._local('serve.frontend', terminal)
        official = panel._local('strata_tokenizer', terminal / 'tools')
        self._template = frontend.ChatTemplate(directory / 'chat_template.jinja')

        def load(name):
            return json.loads((directory / name).read_text(encoding='utf-8'))

        cfg = load('tokenizer.json')
        tokens = [None] * cfg['vocab_size']
        for token, index in load('vocab.json').items():
            tokens[index] = token
        merges = (directory / 'merges.txt').read_text(encoding='utf-8').splitlines()
        self._tokenizer = official.Tokenizer(tokens, merges, load('token_type.json'), cfg['pre'], cfg['special_ids'])
        marker = 'NATIVE_REPAIR_USER_SPAN'
        self._prefix, self._suffix = self._render(marker).split(marker)

    def _render(self, prompt):
        return self._template.render([panel._user(prompt)], reasoning_effort='off')

    def render(self, request):
        """Render a one-user entry, including short batch controls. Grade enforces the project cap."""
        need(type(request) is dict and request.keys() == {'prompt', 'max_tokens'} and
             type(request['prompt']) is str and request['prompt'] and
             type(request['max_tokens']) is int and 1 <= request['max_tokens'] < 2**31,
             'invalid native request')
        prompt = request['prompt']
        text = self._render(prompt)
        need(text == self._prefix + prompt + self._suffix, 'unexpected user span')
        start = len(self._prefix)
        ids = self._tokenizer.encode(text, parse_special=True, plain=[(start, start + len(prompt))])
        need(self.decode(ids) == text, 'reference prompt decoding mismatch')
        return text, ids

    def raw(self, text):
        """Encode a literal continuation without chat framing or special-token parsing."""
        return self._tokenizer.encode(text, parse_special=False)

    def decode(self, ids):
        return self._tokenizer.decode(ids)


def _evidence(request, row, *, spec, trace, rows, index, rendered, prompt_ids, decode):
    if rows is None:
        rows = [row]
    need(type(rows) is list and type(index) is int and 0 <= index < len(rows), 'invalid repair row index')
    # This proves the actual window inputs and picks, not just the two token counts.
    boundary.validate_trace(spec, trace, rows)
    observed = rows[index]
    row_sha = boundary.digest(observed)
    # The trace validator checks the batch row's exact wire types. A separately
    # supplied row must also match canonically: Python equates True, 1 and 1.0.
    need(type(row) is dict and row == observed and boundary.digest(row) == row_sha,
         'wrong response for repair row')
    need(spec['requests'][index] == dict(prompt_ids=prompt_ids, max_tokens=request['max_tokens']) and
         len(prompt_ids) + request['max_tokens'] <= spec['context'], 'repair input or budget mismatch')
    # Decode once in sequence: byte fragments may span tokens and BPE need not be canonical.
    text = decode(observed['ids'])
    need(text == observed['text'], 'repair response decoding mismatch')
    receipt = dict(index=index, spec_sha256=boundary.binding_id(spec), trace_sha256=sha256(trace).hexdigest(),
                   request_sha256=boundary.digest(request), render_sha256=sha256(rendered.encode()).hexdigest(),
                   prompt_ids_sha256=boundary.digest(prompt_ids), row_sha256=row_sha,
                   prompt_tokens=observed['prompt_tokens'], completion_tokens=observed['completion_tokens'],
                   finish_reason=observed['finish_reason'])
    return receipt, text


def _checks(record, text):
    # Run both on the same unedited submission, including after a public failure.
    primary = audit.check(record.primary, text)['ok']
    holdout = audit.check(record.holdout, text)['ok']
    need(type(primary) is bool and type(holdout) is bool, 'invalid repair verdict')
    return dict(checks=2, primary=primary, holdout=holdout, verified=primary and holdout)


def _grade_submission(domain, name, text):
    """Run the pinned checks on an already authenticated, unedited submission."""
    frozen = controls.manifest(_HERE)
    need(frozen['plan_sha256'] == _PROJECT, 'project fixture drift')
    record = costs._record(domain, name)
    provenance = dict(domain=domain, name=name, role='full', tokenizer_sha256=_TOKENIZER,
                      controls_sha256=boundary.digest(frozen), sandbox_sha256=_sha(Path(repairs.SANDBOX.__file__)))
    return provenance, _checks(record, text)


def grade(domain, name, request, row, *, reference, spec, trace, rows=None, index=0):
    """Grade an externally sealed CLI response. For batches provide all rows and its exact index.

    The caller owns the trusted spec and seals the original bytes. This receipt binds
    content, not authority. Primary is public, holdout independent; both must pass.
    """
    need(type(reference) is Reference and request == prepare(domain, name), 'unexpected repair request')
    rendered, ids = reference.render(request)
    evidence, text = _evidence(request, row, spec=spec, trace=trace, rows=rows, index=index,
                               rendered=rendered, prompt_ids=ids, decode=reference.decode)
    provenance, verdict = _grade_submission(domain, name, text)
    receipt = dict(**provenance, **evidence, **verdict)
    return dict(**receipt, grade_sha256=boundary.digest(receipt))
