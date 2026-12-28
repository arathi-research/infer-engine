"""Link the measured #87 object into a private copy of the exact serving recipe."""
from pathlib import Path
import re

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_native_build import Build
from deep256_panel import HERE, need
import deep256_scale_provenance as provenance
import deep256_sm86 as sm86
import deep256_stream_study as stream

ISSUE, TRACK = 89, guard.ENGINE
PIN = HERE/'deep256_cta_engine.sha256'
WRAPPER = HERE/'deep256_cta_dispatch.cpp'
WRAPS = ('cudaGraphInstantiate', 'cudaGraphLaunch', 'cudaGraphExecDestroy')
JOURNAL = 'e2d1399d1c7fd217bdeefbb63b4123cd175e375e1c56cb976bf1f7c0c2157f9f'
EVIDENCE = '378971b996dfb72c7b428a76fff589de4210f909224a90b5576ba59fc6ceae36'
BUILD = '1d156e756cc2d1e0a789a664826e897845fc04241b6097edcca4b168e027e529'
OBJECT = 'dce291a59ee5238dcbd376396d3639d1512bb930de401ff35ec5d76b3cfc200d'


def predecessor(root, *, full=False):
    ticket = root/'public-87-q8-stream.ticket'
    prior = down._json(provenance._pinned(ticket, 'ba9d0f1243cfd4eebfba193b6ba8ae0e6c4dd526647306b59974ca7c605adaf8'))
    run = Path(prior['run'])
    guard.private(run, root, stream.ISSUE)
    journal, verified = run/'q8-stream.jsonl', run/'comparison/verified.json'
    provenance._pinned(journal, JOURNAL, 0o600)
    receipt = down._json(provenance._pinned(verified, '93978a4f671f36540466cdac58932c65b0f7fd1164ebf3ed8a6c028d60f14b36'))
    owner = provenance.handoff._owner(receipt['owner'], prior['boot'])
    if full:
        from deep256_campaign_scale import replay
        proof = replay(run, JOURNAL)
        result = proof['result']
        need(proof['evidence_sha256'] == EVIDENCE and proof['deployment'] is False and result['parity'] is True
             and result['selection'] == 'cta256' and result['passed']['cta256_vs_stock'] is True,
             'unqualified projection predecessor')
    return owner, run/stream.TRACK, {ticket, journal, verified}


def build(run):
    owner = Build(run, TRACK, ISSUE)
    _, prior, _ = predecessor(run.parent)
    source, kernel = prior/'build.json', prior/'stream.o'
    guard.owned(kernel, mode=0o400)
    need(owner.bind(source) == BUILD and owner.bind(kernel) == OBJECT, 'different projection image')
    measured = down._json(source.read_bytes())
    need(measured['outputs'][str(kernel)]['sha256'] == OBJECT and measured['installed_cuda_compile'] == owner.nvcc,
         'unbound projection compiler or object')
    owner.reproduce()
    stage = owner.stage
    obj, binary = stage/'dispatch.o', stage/'strata'
    dump, nm = down._tool('cuobjdump'), down._tool('nm')
    for path in (Path(__file__).resolve(), Path(sm86.__file__).resolve(), WRAPPER, dump, nm):
        owner.bind(path)
    link = owner.link.copy()
    index = link.index(owner.obj)
    link[index:index+1] = [str(owner.fix/'generate.o'), str(obj), str(kernel), *('-Wl,--wrap='+s for s in WRAPS)]
    down._output_arg(link, binary)
    hashes = []
    for _ in range(2):
        owner.compile(owner.cc[:-4], WRAPPER, obj)
        owner.call(link)
        hashes.append(down._digest(binary))
        obj.unlink()
    need(hashes[0] == hashes[1] != down.PINS['helpfix'], 'unstable or unchanged engine link')
    binary.chmod(0o500)
    symbols = owner.call([nm, '--defined-only', binary]).decode().splitlines()
    for name in WRAPS:
        need(sum(line.endswith(' T __wrap_'+name) for line in symbols) == 1, 'missing graph hook: '+name)
    resources = owner.call([dump, '--dump-resource-usage', '-arch', 'sm_86', binary])
    linked = sm86._resources(resources.decode(), {k: row['symbol'] for k, row in measured['linked'].items()})
    need(linked == measured['linked'], 'linked SM86 projection resources changed')
    owner.seal([binary], linked_sha256=hashes, linked=linked, predecessor=EVIDENCE)
    return dict(build_sha256=down._digest(stage/'build.json'), binary_sha256=hashes[0],
                stock_sha256=down.PINS['helpfix'], object_sha256=OBJECT, linked=linked)


def manifest(run):
    stage = run/TRACK
    guard.owned(stage, mode=0o700, directory=True)
    path, binary = stage/'build.json', stage/'strata'
    guard.owned(binary, mode=0o500)
    need(guard.owned(path, mode=0o400).st_size <= 4 << 20, 'oversized engine manifest')
    m = down._json(path.read_bytes())
    pin = PIN.read_text().strip()
    _, prior, _ = predecessor(run.parent)
    need(re.fullmatch('[0-9a-f]{64}', pin) and pin != down.PINS['helpfix'] and
         m['protocol'] == 1 and m['track'] == TRACK and m['engine_sha256'] == down.PINS['helpfix'] and
         m['predecessor'] == EVIDENCE and m['inputs'][str(prior/'stream.o')]['sha256'] == OBJECT and
         m['inputs'][str(prior/'build.json')]['sha256'] == BUILD and m['linked_sha256'] == [pin, pin] and
         m['outputs'].keys() == {str(binary)} and m['outputs'][str(binary)]['realpath'] == str(binary) and
         m['outputs'][str(binary)]['sha256'] == pin, 'unapproved CTA256 engine')
    return m, down._digest(path), pin
