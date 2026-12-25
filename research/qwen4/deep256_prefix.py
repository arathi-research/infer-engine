"""Epoch 28: change only checkpoint placement, never the rendered prompt."""
import deep256_panel as p


def branches(f):
    """Return to a private branch after a sibling, then replace the repository fact."""
    repo = p._salt('repository')
    updated = p._salt('repository-update')
    left, right = p._salt('left'), p._salt('right')
    archive = f.bundle(20000, 'Frozen repository snapshot.\n',
                       [(.5, f'\nCurrent repository key: {repo}\n')], '\nEnd of snapshot.')
    system = p.message('system', archive)
    a = [system, p._user(f'Private branch key: {left}. Return only this private branch key.')]
    b = [system, p._user(f'Private branch key: {right}. Return only this private branch key.')]
    resume = [*a, p.message('assistant', left), p._user('Repeat only my private branch key.')]
    changed = [p.message('system', archive.replace(repo, updated)),
               p._user('Return only the current repository key.')]
    for name, messages, expected in [('branch-a', a, left), ('branch-b', b, right),
                                     ('resume-a', resume, left), ('changed-repo', changed, updated)]:
        yield name, p._body(messages, 64, checkpoint=True, reuse=True), expected


def screen(chat, fixtures, *, pin):
    def request(body):
        # The stock panel also sends a fresh negative control with both opt-outs.
        if pin and body['cache_prompt'] and body['strata_checkpoint']:
            body = dict(body, strata_prefix={'messages': 1})
        return chat(body)

    panel = p._Panel(request, fixtures)
    panel.cached()
    for name, body, expected in branches(fixtures):
        row = panel.measure(name, body, warm=None)
        panel.score(p._answer(row['content'], expected))
    return dict(samples=panel.samples, fingerprints=panel.fingerprints)
