"""Cold request costs for whole-file project context selection, not quality or speed."""
from itertools import combinations
from pathlib import Path

import deep256_campaign as campaign
import deep256_context_closure as closure
import deep256_panel as panel
import deep256_project_controls as controls
import deep256_revision_budget as revision
import deep256_revision_panel as revision_panel
import deep256_shared_writer as writer

ROUTES = ('full', 'selected', 'local')
_DOMAINS = ('library', 'telemetry')
_INLINE = ('Inline the values of any referenced policy constants in the replacement function. '
           'Do not use imports, helpers, or globals.')


def _record(domain, name):
    groups = controls.suites()
    panel.need(domain in _DOMAINS and domain in groups, 'invalid project domain')
    found = [r for r in groups[domain] if r.primary.task.name == name]
    panel.need(len(found) == 1, 'invalid project task')
    return found[0]


def _inventory(domain, files):
    files = controls.files(domain) if files is None else files
    panel.need(type(files) is dict and all(type(k) is str and k and type(v) is str
               for k, v in files.items()), 'invalid project inventory')
    return files


def _selection(record, files):
    selected = closure.select(record.primary.task.prompt, record.primary.broken, files)
    panel.need(type(selected) is tuple and len(set(selected)) == len(selected) and
               selected == tuple(k for k in files if k in selected), 'invalid project selection')
    return selected


def body(domain, name, route, previous=None, reason=None, *, files=None):
    """Construct a single cold request; feedback belongs only to this route's task."""
    record = _record(domain, name)
    panel.need(route in ROUTES, 'invalid project route')
    files = _inventory(domain, files)
    names = tuple(files) if route == 'full' else _selection(record, files) if route == 'selected' else ()
    task = record.primary.task
    if previous is None and reason is None:
        prompt = task.prompt
    else:
        panel.need(revision._content(previous) and revision._content(reason) and
                   reason in revision._REASONS, 'invalid public feedback')
        prompt = writer._whole(task, previous, reason, lambda _role, text, _cap: text, campaign.CAP)
    prefix = ''.join('--- BEGIN PROJECT FILE: ' + name + ' ---\n' + files[name].rstrip() +
                     '\n--- END PROJECT FILE: ' + name + ' ---\n' for name in names)
    text = (prefix + '\n' if prefix else '') + _INLINE + '\n\n' + prompt
    return campaign.off(text, campaign.CAP)


def manifest(fixtures):
    result = {}
    groups = controls.suites()
    panel.need(tuple(groups) == _DOMAINS, 'project domain order mismatch')
    for domain, records in groups.items():
        panel.need(len(records) == 6 and len({r.primary.task.name for r in records}) == 6,
                   'invalid project roster')
        result[domain] = []
        for record in records:
            name = record.primary.task.name
            requests = {route: body(domain, name, route) for route in ROUTES}
            bindings = {}
            for route, request in requests.items():
                if route == 'local' and request == requests['selected']:
                    bindings[route] = bindings['selected']
                else:
                    bindings[route] = revision_panel._binding(fixtures, request)
            panel.need(all(v['n'] + campaign.CAP <= panel.CONTEXT for v in bindings.values()),
                       'project request exceeds context')
            # Equal requests must have exactly equal render and token bindings, and vice versa.
            for left, right in combinations(ROUTES, 2):
                same = requests[left] == requests[right]
                panel.need(same == (bindings[left]['render'] == bindings[right]['render']) and
                           same == (bindings[left]['request'] == bindings[right]['request']),
                           'inconsistent project request binding')
            result[domain].append(dict(name=name, **bindings))
    return result


def _fallbacks(selected, full):
    panel.need(len(selected) == len(full) == 6 and
               all(type(n) is int and n > 0 for n in (*selected, *full)), 'invalid project costs')
    base, reference = sum(selected), sum(full)
    rows = []
    for size in range(7):
        charges = [base + sum(full[i] for i in subset)
                   for subset in combinations(range(6), size)]
        maximum = max(charges)
        rows.append(dict(fallbacks=size, subsets=len(charges), max_tokens=maximum,
                         min_saving=1 - maximum / reference))
    first = next((row['fallbacks'] for row in rows if row['max_tokens'] >= reference), None)
    return rows, first


def _domain(domain, records, bindings):
    files = _inventory(domain, None)
    panel.need(len(records) == len(bindings) == 6, 'invalid project costs')
    rows = []
    for record, binding in zip(records, bindings, strict=True):
        name = record.primary.task.name
        panel.need(binding['name'] == name, 'project binding order mismatch')
        selected = _selection(record, files)
        required = controls.required(domain, name)
        panel.need(type(required) is tuple and all(k in files for k in required), 'invalid dependency oracle')
        rows.append(dict(kind=('local', 'direct', 'transitive')[min(len(required), 2)],
                         full=binding['full']['n'], selected=binding['selected']['n'],
                         local=binding['local']['n'], coverage=all(k in selected for k in required),
                         selected_files=len(selected), required_files=len(required)))
    full = [row['full'] for row in rows]
    selected = [row['selected'] for row in rows]
    local = [row['local'] for row in rows]
    subsets, first = _fallbacks(selected, full)
    saving = 1 - sum(selected) / sum(full)
    categories = {}
    for kind in ('local', 'direct', 'transitive'):
        group = [row for row in rows if row['kind'] == kind]
        categories[kind] = {route: sum(row[route] for row in group) for route in ROUTES}
        categories[kind]['coverage'] = all(row['coverage'] for row in group)
    coverage = all(row['coverage'] for row in rows)
    first_below = next((r['fallbacks'] for r in subsets if 4 * r['max_tokens'] > 3 * sum(full)), None)
    return dict(tasks=rows, categories=categories, full=sum(full), selected=sum(selected), local=sum(local),
                pristine_saving=saving, coverage=coverage, fallback_subsets=subsets,
                first_erasing_fallbacks=first, first_below_quarter=first_below,
                screen=coverage and first_below != 0)


def study(source: Path) -> dict:
    receipt = controls.manifest(source)
    fixtures = panel.fixtures()
    bindings = manifest(fixtures)
    groups = controls.suites()
    domains = {domain: _domain(domain, groups[domain], bindings[domain]) for domain in _DOMAINS}
    return dict(**receipt, tokenizer_sha256=fixtures.digest, bindings_sha256=panel.digest(bindings),
                domains=domains, screen=all(d['screen'] for d in domains.values()))
