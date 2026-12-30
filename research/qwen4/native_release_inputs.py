"""The three #221 counterexamples, stopped immediately after the disputed pick."""
import deep256_campaign_guard as guard
import native_inputs as native
import native_qualify_inputs as qualify
import native_session_inputs as sessions

# Parent request, exclusive output cap. The driver consumes only cap-1 picks.
CASES = ((8, 30), (2, 61), (10, 56))
NROWS = 2 * len(CASES)
PANEL_SHA = '64538ecea6a5cdde7cb187748718a9e27608e4164ad6d68882dc1c956db8ff7a'
# Canonical digest of the common generated prefix, then the prefix including
# the disputed prediction on each placement (A, B). No prompt or answer text.
HISTORY = (
    ('affb268cb0003e45f48d74915801dc2f468eeb57e176c76472a8636f47e68abb',
     'a3ecc60ab1e4ee556050523a69cd360e763f702c6f7ce1fd4121a86a385d4734',
     '5353cbfd11958d5b60035ae3ccb605c02ca2885a43dd1ae2eca28871a9fafa56'),
    ('626373026db604523edda6ee68a946ebe84df3eee4a5289a73434e6b494899e2',
     '4d3d3e7c6e26451e2d0ad89cb8119abdf9ae83af0a766abc51dcecf1debbd2fd',
     '41a02ec1a808931395874507de6e52bfc02b559290373135d59184b0fb01c2e5'),
    ('8f58f33b294f847f42b3b599181fa0c467e95028542ace50e86d7c759d05e0b2',
     '2c0b326dc55fffadeb0fa9170229b7d44f642eba98aa02cd44c1487fdcc53972',
     '9153cc2ec6235e6519306cfa382a1fdc275605131a3b48b8caa8d213fbac4231'),
)


def make_plan(previous, reference):
    qualify.check_plan(previous, reference)
    batch, specs = [], []
    for ordinal, cap in CASES:
        row = previous['requests']['A'][ordinal]
        spec = previous['specs']['A1']['requests'][ordinal]
        for op in ('save', 'reuse'):
            batch.append(dict(row, op=op, max_tokens=cap))
            specs.append(dict(spec, max_tokens=cap))
    diagnostic = dict(marker=previous['marker'], requests={'A': batch, 'B': batch},
                      specs={arm: dict(requests=specs) for arm in native.ORDER})
    check_plan(diagnostic, reference)
    return diagnostic


def check_plan(diagnostic, reference):
    if guard.digest(diagnostic) != PANEL_SHA:
        raise ValueError('not the six frozen answer probes')
    for i in range(0, NROWS, 2):
        row = diagnostic['requests']['A'][i]
        rendered, ids = reference.render(sessions._plain(row))
        if ids != diagnostic['specs']['A1']['requests'][i]['prompt_ids'] or reference.decode(ids) != rendered:
            raise ValueError('changed probe tokenization')


def preflight(diagnostic, reference, binary, binary_sha, pack):
    sessions._preflight(diagnostic, reference, binary, binary_sha, pack, check_plan)
