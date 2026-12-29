"""Exact repeated repairs across two stock starts, not a field duplicate rate.

A1_to_A2 substitutes A1's complete response for the observed A2 request.
Only the skipped request's work is avoided; neither checkpoint seed is saved.
Equal request and render hashes do not establish equal internal cache state.
"""
from pathlib import Path

import deep256_campaign as campaign
import deep256_cta_panel as cta
import deep256_lazy_sources as sources
from deep256_panel import _json, digest, need


def _direction(donor, repeat):
    return dict(avoided_input_positions=sum(r['n'] for r in repeat),
                avoided_read_positions=sum(r['native']['prompt_n'] for r in repeat),
                cached_positions=sum(r['native']['cache_n'] for r in repeat),
                avoided_decode_tokens=sum(r['out'] for r in repeat),
                repeat_verified=sum(r['verified'] for r in repeat),
                reused_verified=sum(r['verified'] for r in donor),
                lost=sum(r['verified'] and not d['verified'] for d, r in zip(donor, repeat, strict=True)),
                gained=sum(d['verified'] and not r['verified'] for d, r in zip(donor, repeat, strict=True)))


def _group(first, second):
    def changed(key):
        return sum(a[key] != b[key] for a, b in zip(first, second, strict=True))

    return dict(pairs=len(first), answer_changes=changed('answer'), cache_count_changes=changed('cached'),
                primary_changes=changed('primary'), independent_pairs=sum(r['holdout'] is not None for r in first),
                independent_changes=changed('holdout'), verified_changes=changed('verified'),
                A1_to_A2=_direction(first, second), A2_to_A1=_direction(second, first))


def _compare(manifest, long_manifest, first, second):
    roster = campaign.tasks()
    cta._manifests(manifest, long_manifest, roster)
    need(all(binding['request'] == digest(campaign.off(task.prompt))
             for binding, task in zip(manifest[1:23], roster, strict=True)), 'short request drift')
    # The frozen long manifest binds each seeded history and the expected seed
    # answer. Validate both starts independently, including native cache splits.
    for panel in (first, second):
        cta._validate(panel, manifest, long_manifest, roster)
    groups = dict(short_original=_group(first['cases'][:16], second['cases'][:16]),
                  short_transfer=_group(first['cases'][16:], second['cases'][16:]),
                  warm_transfer=_group(first['long'], second['long']))
    # A verified identity change is a loss in exactly one reuse direction.
    return dict(groups=groups, screen=all(g['answer_changes'] == g['verified_changes'] == 0
                                         for g in groups.values()))


def study(source: Path) -> dict:
    plan = _json(sources._read(source/'plan.json', 'direct_plan'))
    spec, cfg = plan['spec'], plan['cfg']
    need(plan['issue'] == 89 and plan['track'] == 'cta-engine' and spec['order'] == list(cta.ORDER)
         and spec['retries'] == 0 and spec['profile'] == plan['profile'] == 'SOLO' and plan['seed'] == 173
         and not cfg['extra_env'] and campaign.Profile.SOLO.argv(cfg) == plan['stock_argv'],
         'unmatched stock configuration')
    first, second = (_json(sources._read(source/'comparison'/arm/'panel.json', 'direct_'+arm))
                     for arm in ('A1', 'A2'))
    return _compare(plan['cases'], spec['long_manifest'], first, second)
