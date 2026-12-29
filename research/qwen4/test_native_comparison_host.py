"""Host only: python3 -B test_native_comparison_host.py PACK STRATA_SOURCE_ROOT STRP

Real tokenizer, profile and isolated grading; fabricated diagnostic receipts only.
No generation. Neither the fabricated picks nor their grades are model results.
"""
from pathlib import Path
import sys

import deep256_panel as panel
import deep256_project_costs as costs
import native_coding as coding
from native_comparison import compare
from test_native_comparison import _bundles, _flip, _plan, _seals


def main(pack, source, profile_path):
    reference = coding.Reference(pack, source)
    profile = profile_path.read_bytes()
    plan = _plan(profile, reference)
    record = costs._record(*coding.CASE)
    # Deliberately noncanonical, single-byte picks for labelled ASCII fixtures.
    # No answer is passed to the renderer or encoded from a model response.
    alphabet = {reference.decode([i]): i for i in range(256)}

    def fixture(code):
        panel.need(all(code.rstrip() not in r['prompt'] for r in plan['requests']),
                   'repair control leaked into a prompt')
        arithmetic = [alphabet[c] for c in 'The sum is 42']
        marker = [alphabet[c] for c in plan['marker']]
        repair = [alphabet[c] for c in f'```python\n{code.rstrip()}\n```']
        return _bundles(plan, reference, [arithmetic, marker, arithmetic, arithmetic[:1], repair])

    def replay(bundles, seals):
        return compare(plan, seals, bundles, profile=profile, reference=reference)

    for code, verified in ((record.primary.gold, True), (record.near_miss, False)):
        bundles = fixture(code)
        seals = _seals(plan, bundles)
        result = replay(bundles, seals)
        expected = dict(outcome='equal' if verified else 'coding_failure', difference=None,
                        coding=dict(primary=True, holdout=verified, verified=verified, checks=2),
                        timing=False, deployment=False)
        panel.need(result == expected, 'unexpected labelled sandbox control outcome')

    # Same well-formed change, first against the frozen inventory, then as an
    # independently sealed synthetic difference before the final visible text.
    native = bundles['B2']
    changed = dict(bundles, B2=dict(native, head=_flip(native['head'], 5, 1)))
    swapped = dict(bundles, B1=native, B2=bundles['B1'])
    for invalid, inventory in ((changed, seals), (swapped, _seals(plan, swapped))):
        try:
            replay(invalid, inventory)
        except ValueError:
            pass
        else:
            raise AssertionError('tampered or swapped fixture accepted')
    result = replay(changed, _seals(plan, changed))
    panel.need(result == dict(outcome='mismatch', coding=None, timing=False, deployment=False,
                              difference=dict(left='A1', right='B2', control_request=4,
                                              request=4, position=1, field='head')),
               'head divergence was not localized before grading')
    print('Fabricated diagnostic controls only: 4 sandbox checks, head divergence and seal rejection')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
