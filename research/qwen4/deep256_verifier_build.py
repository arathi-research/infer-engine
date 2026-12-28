"""One fixed-input generator, two isolated projection links, no installer."""
from pathlib import Path
import re

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_cta_build as cta
import deep256_engine_ticket as lease
from deep256_native_build import Build
from deep256_panel import HERE, need
from deep256_scale_provenance import _pinned, handoff
import deep256_sm86 as sm86

ISSUE, TRACK = 91, guard.VERIFIER
PIN = HERE/'deep256_verifier.sha256'
PATCH = HERE/'deep256_verifier_tape.patch'
JOURNAL = 'eb621aabbf1dda352f09a5943aa5bf17be13a3f1ffc711288750e606350fffaa'
EVIDENCE = 'f805a99ccc2f6a4f29b5203fd7d67a59eff08cb3afee12e0dd102c610be11060'
TICKET = '610e489a4f06c3d1c52072029050383c30cdf76b64c2906075ebbd3c5e3acf14'
HANDOFF = '44a33dc236488e7b275c277150e7c554fafee087c8fa212a582b4a33b71b9bbb'
BUILD = 'a6f9a749e1de9015404114e0a1c140b1393076524a92f0b99656032f6ca02dfe'
WRAPPER = 'dbe3846a37796a6b983d6e687fd3d05213ae2af310489d70b99c9d3d0bd1a942'


def predecessor(root, *, full=False):
    ticket = root/'public-89-cta-engine.ticket'
    prior = down._json(_pinned(ticket, TICKET))
    run = Path(prior['run'])
    guard.private(run, root, cta.ISSUE)
    journal, verified = run/'cta-engine.jsonl', run/'comparison/verified.json'
    _pinned(journal, JOURNAL, 0o600)
    receipt = down._json(_pinned(verified, HANDOFF))
    owner = handoff._owner(receipt['owner'], prior['boot'])
    need(receipt['idle'] is True and receipt['restarted'] is True, 'no verified public 89 return')
    if full:
        import deep256_campaign_engine as engine
        replay = lease.replay(run, JOURNAL, engine)
        need(replay['evidence_sha256'] == EVIDENCE and replay['deployment'] is False and
             replay['result']['passed'] is False, 'different engine predecessor')
    return owner, run/cta.TRACK, {ticket, journal, verified}


def _dispatch(owner, path):
    # The old image samples launches 1,33,... . This short trace needs a
    # witness inside *each* verifier call, not just at startup or prefill.
    need(owner.bind(cta.WRAPPER) == WRAPPER, 'unexpected graph wrapper')
    src = cta.WRAPPER.read_bytes()
    sampling = b'        if ((serial - 1) % 32 == 0)\n    '
    need(src.count(sampling) == 1, 'unexpected graph sampling condition')
    path.write_bytes(src.replace(sampling, b''))


def build(run):
    owner = Build(run, TRACK, ISSUE)
    stage = owner.stage
    _, prior, _ = predecessor(run.parent)
    _, device, _ = cta.predecessor(run.parent)
    archive, kernel = prior/'build.json', device/'stream.o'
    measured = down._json(_pinned(archive, BUILD))
    guard.owned(kernel, mode=0o400)
    need(owner.bind(archive) == BUILD and owner.bind(kernel) == cta.OBJECT == measured['inputs'][str(kernel)]['sha256']
         and measured['installed_cuda_compile'] == owner.nvcc, 'different measured device object')
    dump = down._tool('cuobjdump')
    for path in (Path(__file__).resolve(), Path(cta.__file__).resolve(), Path(sm86.__file__).resolve(), dump):
        owner.bind(path)
    owner.reproduce(compile_generator=True)
    source, wrapper = stage/'generate.cpp', stage/'dispatch.cpp'
    owner.patch(owner.fix/'generate.cpp', PATCH, source)
    _dispatch(owner, wrapper)
    gen, obj = stage/'generate.o', stage/'dispatch.o'
    binaries = {name: stage/('strata-'+name) for name in ('A', 'B')}
    link = owner.link.copy()
    i = link.index(owner.obj)
    link[i:i+1] = [str(gen), str(obj), str(kernel), *('-Wl,--wrap='+s for s in cta.WRAPS)]
    down._output_arg(link, binaries['B'])
    digests = []
    for _ in range(2):
        owner.compile([*owner.cc[:-4], '-iquote', HERE], source, gen)
        owner.compile(owner.cc[:-4], wrapper, obj)
        stock = owner.relink(gen, binaries['A'])
        owner.call(link)
        digests.append(dict(A=stock, B=down._digest(binaries['B'])))
        gen.unlink()
        obj.unlink()
    need(digests[0] == digests[1] and len({*digests[0].values(), down.PINS['helpfix']}) == 3,
         'unreproducible or unchanged fixed-work images')
    resources = owner.call([dump, '--dump-resource-usage', '-arch', 'sm_86', binaries['B']])
    symbols = {k: row['symbol'] for k, row in measured['linked'].items()}
    need(sm86._resources(resources.decode(), symbols) == measured['linked'], 'different CTA resources')
    for path in binaries.values():
        path.chmod(0o500)
    for path in (source, wrapper):
        path.chmod(0o400)
    owner.seal([*binaries.values(), source, wrapper], linked_sha256=digests, predecessor=EVIDENCE)
    return dict(build_sha256=down._digest(stage/'build.json'), binaries=digests[0],
                stock_sha256=down.PINS['helpfix'], object_sha256=cta.OBJECT)


def pins():
    values = PIN.read_text().splitlines()
    need(len(values) == 2 and len({*values, down.PINS['helpfix']}) == 3 and
         all(re.fullmatch('[a-f0-9]{64}', s) for s in values), 'invalid verifier pins')
    return dict(zip(('A', 'B'), values, strict=True))


def manifest(run):
    stage = run/TRACK
    guard.owned(stage, mode=0o700, directory=True)
    path = stage/'build.json'
    need(guard.owned(path, mode=0o400).st_size <= 4 << 20, 'oversized verifier manifest')
    m = down._json(path.read_bytes())
    approved = pins()
    _, device, _ = cta.predecessor(run.parent)
    _, prior, _ = predecessor(run.parent)
    need(m['protocol'] == 1 and m['track'] == TRACK and m['predecessor'] == EVIDENCE and
         m['engine_sha256'] == down.PINS['helpfix'] and m['linked_sha256'] == [approved, approved] and
         m['inputs'][str(device/'stream.o')]['sha256'] == cta.OBJECT and
         m['inputs'][str(prior/'build.json')]['sha256'] == BUILD and
         m['inputs'][str(cta.WRAPPER)]['sha256'] == WRAPPER and
         set(m['outputs']) == {str(stage/name) for name in ('strata-A', 'strata-B', 'generate.cpp', 'dispatch.cpp')},
         'unapproved verifier build')
    for role, pin in approved.items():
        binary = stage/('strata-'+role)
        guard.owned(binary, mode=0o500)
        output = m['outputs'][str(binary)]
        need(output['realpath'] == str(binary) and output['sha256'] == pin, 'different verifier image')
    return m, down._digest(path), approved
