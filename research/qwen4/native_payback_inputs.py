"""Private three-cut repair panel and linked-tokenizer preflight."""
import deep256_project_controls as controls
import deep256_project_costs as costs
import native_coding as coding
import native_inputs as native
import native_repair_inputs as repair
import native_session_inputs as sessions

NROWS = 13
CASES = (repair._LIBRARY[0], repair._TELEMETRY[2], repair._LIBRARY[4])
STARTS = (0, 4, 8)
_FIXED_CUTS = (8, 384)
_PREVIOUS_MAX_CUT = 744
_MAX_PROMPT_IDS = 18_000


def _build(marker, reference):
    panel = repair._Panel(marker)
    files = controls.files('library') | controls.files('telemetry')
    prompts = [dict(coding._cli(costs.body(*case, 'full', files=files)), max_tokens=repair._REPAIR_CAP)
               for case in CASES]
    project_prefix, variants = repair._project_tokens(prompts, next(reversed(files)), reference, marker)
    maximal = repair._cut(project_prefix, variants, reference)
    if maximal <= _PREVIOUS_MAX_CUT:
        raise ValueError('payback maximal cut must exceed the preceding maximum')
    # The maximal cut already proves ID equality and distinct, nonempty suffixes
    # at every shorter cut; the short boundaries still have to decode cleanly.
    if not all(repair._inside_files(project_prefix, variants[0], cut, reference) for cut in _FIXED_CUTS):
        raise ValueError('payback fixed cut is not inside the rendered project prefix')

    arithmetic = repair._arithmetic(reference, marker)

    def add(request, ids, cut, branch, op, revision):
        panel.add(request, ids, 'split', op, cut=cut, share='project', branch=branch, revision=revision)

    for cut in (*_FIXED_CUTS, maximal):
        for i, ((_, name), request, ids) in enumerate(zip(CASES, prompts, variants, strict=True)):
            add(request, ids, cut, name, 'save' if i == 0 else 'reuse', panel.revision)
        if cut != maximal:
            panel.reset(*arithmetic)

    # Both probes attempt reuse, without saving over the original image.
    for revision in ('changed', panel.revision):
        add(prompts[-1], variants[-1], maximal, CASES[-1][1], 'reuse', revision)

    if sum(len(row['prompt_ids']) for row in panel.specs) > _MAX_PROMPT_IDS:
        raise ValueError('payback worker prompt ID ceiling exceeded')
    return panel.plan()


def make_plan(previous, reference):
    """Use the marker only after validating the authenticated #213 diagnostic."""
    repair.check_plan(previous, reference)
    return _build(previous['marker'], reference)


def check_plan(diagnostic, reference):
    """Rebuild the panel, including exact token cuts, independently of saved inputs."""
    if type(diagnostic) is not dict or not native._same(diagnostic, _build(diagnostic.get('marker'), reference)):
        raise ValueError('payback plan drift')


def preflight(diagnostic, reference, binary, binary_sha, pack):
    """Cross-check all 13 full renders and token sequences with the linked executable."""
    sessions._preflight(diagnostic, reference, binary, binary_sha, pack, check_plan)
