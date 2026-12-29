"""Measure source closure and cold costs on valid and deliberately broken project snapshots."""
import ast
import io
from itertools import islice
from pathlib import Path
import re
import tokenize

import deep256_context_closure as closure
import deep256_panel as panel
import deep256_project_controls as controls
import deep256_project_costs as costs


_GROWTH = {'grown_4x': 4, 'grown_16x': 16}
_FAULTS = ('collision', 'missing_transitive')
_WORD = re.compile(r'\b[A-Za-z_][A-Za-z_0-9]*\b')


def _bindings(files):
    # The control manifest has validated these as single-name assignments.
    return {stmt.targets[0].id: (filename, stmt)
            for filename, text in files.items() for stmt in ast.parse(text).body}


def _grow(files, names, count):
    tokenized = {filename: tuple(tokenize.generate_tokens(io.StringIO(text).readline))
                 for filename, text in files.items()}
    grown = files.copy()
    for i in range(1, count):
        prefix = f'POLICY_GROUP{i}_'
        for filename, tokens in tokenized.items():
            # Rename bindings and their references together without changing literals or comments.
            grown[f'group{i}_{filename}'] = tokenize.untokenize(
                t._replace(string=prefix + t.string) if t.type == tokenize.NAME and t.string in names else t
                for t in tokens)
    panel.need(len(grown) == count * len(files), 'policy group inventory collision')
    return grown


def _transitive_fault(bindings, records):
    # Find a genuinely used cross-file edge in the public sources without consulting the oracle.
    for i, record in enumerate(records):
        requested = set(_WORD.findall(record.primary.task.prompt))
        for name, (filename, stmt) in bindings.items():
            if name not in requested:
                continue
            for ref in ast.walk(stmt.value):
                if isinstance(ref, ast.Name) and ref.id in bindings and ref.id not in requested:
                    dependency_file, dependency = bindings[ref.id]
                    if dependency_file != filename:
                        return i, ref.id, dependency_file, dependency
    panel.need(False, 'no transitive fault target in public project')


def _variants(files, records):
    bindings = _bindings(files)
    witness, name, filename, stmt = _transitive_fault(bindings, records)
    grown = _grow(files, bindings.keys(), max(_GROWTH.values()))
    variants = {
        'original': files,
        # Reverse definition blocks, preserving the source within every individual file.
        'permuted': dict(reversed(files.items())),
        'grown_4x': dict(islice(grown.items(), _GROWTH['grown_4x'] * len(files))),
        'grown_16x': grown,
    }
    panel.need('alternate_policy.py' not in files, 'fault file already exists')
    variants['collision'] = {**files, 'alternate_policy.py': f'{name} = None\n'}
    lines = files[filename].splitlines(keepends=True)
    variants['missing_transitive'] = {**files, filename: ''.join(lines[:stmt.lineno - 1] + lines[stmt.end_lineno:])}
    return variants, witness


def _bodies(domain, record, files, local):
    task = record.primary.task
    chosen = frozenset(closure.select(task.prompt, record.primary.broken, files))
    full = costs.body(domain, task.name, 'full', files=files)
    selected = costs.body(domain, task.name, 'selected', files=files)
    tail = local['messages'][0]['content']
    panel.need(tail.endswith(task.prompt) and all(req['messages'][0]['content'].endswith(tail)
               for req in (full, selected)), 'project task instructions changed')
    return chosen, full, selected


def _tokens(fixtures, body):
    _, n = fixtures.measure(body)
    panel.need(type(n) is int and 0 < n <= panel.CONTEXT - body['max_tokens'], 'invalid project token count')
    return n


def _totals(rows):
    totals = {key: sum(row[key] for row in rows) for key in ('full_tokens', 'selected_tokens', 'local_tokens')}
    return dict(**totals, tasks=len(rows), saving=1 - totals['selected_tokens'] / totals['full_tokens'],
                exact_closures=sum(row['exact_closure'] is True for row in rows),
                full_fallbacks=sum(row['fallback_to_full'] for row in rows))


def _domain(domain, records, fixtures):
    original = controls.files(domain)
    variants, witness = _variants(original, records)
    by_variant = {label: [] for label in variants}
    for i, record in enumerate(records):
        name = record.primary.task.name
        local = costs.body(domain, name, 'local')
        local_tokens = _tokens(fixtures, local)
        required = frozenset(controls.required(domain, name))
        for label, files in variants.items():
            chosen, full, selected = _bodies(domain, record, files, local)
            if label == 'original':
                baseline = chosen
            full_tokens = _tokens(fixtures, full)
            selected_tokens = (full_tokens if selected == full else
                               local_tokens if selected == local else _tokens(fixtures, selected))
            valid = label not in _FAULTS
            by_variant[label].append(dict(
                full_tokens=full_tokens, selected_tokens=selected_tokens, local_tokens=local_tokens,
                selected_files=len(chosen), baseline_required_files=len(required),
                baseline_required_files_in_context=len(chosen & required),
                exact_closure=chosen == required if valid else None,
                same_membership=chosen == baseline if valid else None,
                fallback_to_full=chosen == files.keys() and selected == full and selected != local,
                fault_witness=not valid and i == witness,
            ))
    return {label: dict(snapshot_sha256=panel.digest(list(variants[label].items())),
                        repository_files=len(variants[label]), rows=rows, **_totals(rows),
                        screen=all(row['fallback_to_full'] if label in _FAULTS else
                                   row['exact_closure'] and row['same_membership'] for row in rows))
            for label, rows in by_variant.items()}


def study(source: Path) -> dict:
    receipt = controls.manifest(source)
    fixtures = panel.fixtures()
    domains = {domain: _domain(domain, records, fixtures) for domain, records in controls.suites().items()}
    variants = {}
    for label in domains['library']:
        projects = {domain: metrics[label] for domain, metrics in domains.items()}
        rows = [row for project in projects.values() for row in project['rows']]
        totals = _totals(rows)
        screen = all(project['screen'] for project in projects.values())
        if label in _GROWTH:
            screen &= 4 * totals['selected_tokens'] <= 3 * totals['full_tokens']
        variants[label] = dict(**totals, projects=projects, screen=screen)
    return dict(**receipt, tokenizer_sha256=fixtures.digest, variants=variants,
                screen=all(result['screen'] for result in variants.values()))
