"""Paired private projection links with an authenticated, single-use predecessor."""
from dataclasses import dataclass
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

PATCH = HERE/'deep256_verifier_tape.patch'
BUILD = 'a6f9a749e1de9015404114e0a1c140b1393076524a92f0b99656032f6ca02dfe'
WRAPPER = 'dbe3846a37796a6b983d6e687fd3d05213ae2af310489d70b99c9d3d0bd1a942'
GENERATOR = '9946a2316d5f46e31283c8b91fc817bbf0c594d17005cd670fef0da3e4783d22'
TAPE = '562e7691cb92219529f23b614e1948a705000759d6e812d77a5030e1e1f833d0'
PREFILL_SOURCE = 'c384f930cc7b92f99a8ff2737d2d2b7a82544e6d975532b7ead30f1245920cca'
STEP_SOURCE = '9c657c141f1ea5b035b6e4ae4fb2e5d50c03bf6f021f25cdf98eed5bd9961ec4'
STEP_TAPE = 'ea57a0041d0f680389b218a9798fcb0d2b2018d874fe4b2549210d1b3b683134'
STAMP = HERE/'deep256_step_stamp.cu'


def _dispatch(owner, path):
    # The old image samples launches 1,33,... . This short trace needs a
    # witness inside *each* verifier call, not just at startup or prefill.
    need(owner.bind(cta.WRAPPER) == WRAPPER, 'unexpected graph wrapper')
    src = cta.WRAPPER.read_bytes()
    sampling = b'        if ((serial - 1) % 32 == 0)\n    '
    need(src.count(sampling) == 1, 'unexpected graph sampling condition')
    path.write_bytes(src.replace(sampling, b''))


def _step_sources(owner, base, source, wrapper):
    # Reconstruct the measured #93 source first. Never patch the installed tree.
    prompt = owner.stage/'prefill.cpp'
    header = owner.stage/'step_tape.hpp'
    owner.patch(base, HERE/'deep256_prefill_share.patch', prompt)
    prompt.chmod(0o400)
    need(owner.bind(prompt) == PREFILL_SOURCE and owner.bind(cta.WRAPPER) == WRAPPER,
         'different prefill source or dispatch base')
    owner.patch(prompt, HERE/'deep256_step_generator.patch', source)
    owner.patch(HERE/'deep256_verifier_tape.hpp', HERE/'deep256_step_tape.patch', header)
    header.chmod(0o400)
    need(owner.bind(header) == STEP_TAPE and down._digest(source) == STEP_SOURCE,
         'unexpected verifier timing overlay')
    owner.patch(cta.WRAPPER, HERE/'deep256_step_dispatch.patch', wrapper)


def _step_links(owner, wrapper, obj, link, binaries):
    # Both arms observe their launches. Only B substitutes kernels. Both carry
    # the same dormant timer stub for the separate, instrumented final pair.
    stamp = owner.stage/'stamp.o'
    owner.compile(owner.nvcc[:-4], STAMP, stamp)
    link = [*link]
    link.insert(link.index(str(obj)), str(stamp))
    images = {}
    for role, binary in binaries.items():
        owner.compile([*owner.cc[:-4], '-iquote', HERE, '-DDEEP256_STEP_CTA='+str(int(role == 'B'))],
                      wrapper, obj)
        down._output_arg(link, binary)
        owner.call(link)
        images[role] = down._digest(binary)
        obj.unlink()
    stamp.unlink()
    return images


def source_root(manifest):
    # A released build can belong to a sibling checkout. Resolve both the
    # wrapper and its pin in that same sealed tree, never by basename alone.
    suffix = '/research/qwen4/'+cta.WRAPPER.name
    matches = [Path(p) for p in manifest['inputs'] if p.endswith(suffix)]
    need(len(matches) == 1 and manifest['inputs'][str(matches[0])]['sha256'] == WRAPPER,
         'unbound graph wrapper')
    return matches[0].parent


@dataclass(frozen=True)
class Images:
    ISSUE: int
    TRACK: str
    PIN: Path
    previous: tuple[int, str]
    ticket_sha: str
    journal_sha: str
    handoff_sha: str
    EVIDENCE: str

    def predecessor(self, root, *, full=False):
        issue, track = self.previous
        ticket = root/f'public-{issue}-{track}.ticket'
        prior = down._json(_pinned(ticket, self.ticket_sha))
        run = Path(prior['run'])
        guard.private(run, root, issue)
        journal, verified = run/(track+'.jsonl'), run/'comparison/verified.json'
        _pinned(journal, self.journal_sha, 0o600)
        receipt = down._json(_pinned(verified, self.handoff_sha))
        owner = handoff._owner(receipt['owner'], prior['boot'])
        need(receipt['idle'] is True and receipt['restarted'] is True, 'no verified predecessor return')
        if full:
            if track == guard.ENGINE:
                import deep256_campaign_engine as study
            else:
                from deep256_campaign_verifier import STUDIES
                study = STUDIES[track]
            result = lease.replay(run, self.journal_sha, study)
            need(result['evidence_sha256'] == self.EVIDENCE and result['deployment'] is False and
                 result['result']['passed'] is False, 'different engine predecessor')
        return owner, run/track, {ticket, journal, verified}

    def build(self, run):
        owner = Build(run, self.TRACK, self.ISSUE)
        stage = owner.stage
        _, prior, _ = VERIFIER.predecessor(run.parent)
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
        base = source if self.TRACK == guard.VERIFIER else stage/'fixed.cpp'
        owner.patch(owner.fix/'generate.cpp', PATCH, base)
        base.chmod(0o400)
        need(down._digest(base) == GENERATOR and owner.bind(HERE/'deep256_verifier_tape.hpp') == TAPE,
             'changed fixed-input generator')
        if self.TRACK == guard.STEP:
            _step_sources(owner, base, source, wrapper)
        else:
            if self.TRACK == guard.PREFILL:
                owner.patch(base, HERE/'deep256_prefill_share.patch', source)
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
            if self.TRACK == guard.STEP:
                digests.append(_step_links(owner, wrapper, obj, link, binaries))
            else:
                owner.compile(owner.cc[:-4], wrapper, obj)
                stock = owner.relink(gen, binaries['A'])
                owner.call(link)
                digests.append(dict(A=stock, B=down._digest(binaries['B'])))
                obj.unlink()
            gen.unlink()
        need(digests[0] == digests[1] and len({*digests[0].values(), down.PINS['helpfix']}) == 3,
             'unreproducible or unchanged fixed-work images')
        resources = owner.call([dump, '--dump-resource-usage', '-arch', 'sm_86', binaries['B']])
        symbols = {k: row['symbol'] for k, row in measured['linked'].items()}
        need(sm86._resources(resources.decode(), symbols) == measured['linked'], 'different CTA resources')
        for path in binaries.values():
            path.chmod(0o500)
        for path in (source, wrapper):
            path.chmod(0o400)
        owner.seal([*binaries.values(), source, wrapper], linked_sha256=digests, predecessor=self.EVIDENCE)
        return dict(build_sha256=down._digest(stage/'build.json'), binaries=digests[0],
                    stock_sha256=down.PINS['helpfix'], object_sha256=cta.OBJECT)

    def pins(self):
        values = self.PIN.read_text().splitlines()
        need(len(values) == 2 and len({*values, down.PINS['helpfix']}) == 3 and
             all(re.fullmatch('[a-f0-9]{64}', s) for s in values), 'invalid verifier pins')
        return dict(zip(('A', 'B'), values, strict=True))

    def manifest(self, run):
        stage = run/self.TRACK
        guard.owned(stage, mode=0o700, directory=True)
        path = stage/'build.json'
        need(guard.owned(path, mode=0o400).st_size <= 4 << 20, 'oversized verifier manifest')
        m = down._json(path.read_bytes())
        approved = self.pins()
        _, device, _ = cta.predecessor(run.parent)
        _, prior, _ = VERIFIER.predecessor(run.parent)
        root = source_root(m)
        need(m['protocol'] == 1 and m['track'] == self.TRACK and m['predecessor'] == self.EVIDENCE and
             m['engine_sha256'] == down.PINS['helpfix'] and m['linked_sha256'] == [approved, approved] and
             m['inputs'][str(device/'stream.o')]['sha256'] == cta.OBJECT and
             m['inputs'][str(prior/'build.json')]['sha256'] == BUILD and
             m['inputs'][str(root/'deep256_verifier_tape.hpp')]['sha256'] == TAPE and
             set(m['outputs']) == {str(stage/name) for name in ('strata-A', 'strata-B', 'generate.cpp', 'dispatch.cpp')},
             'unapproved verifier build')
        if self.TRACK in (guard.PREFILL, guard.STEP):
            need(m['inputs'][str(stage/'fixed.cpp')]['sha256'] == GENERATOR and
                 all(m['inputs'][str(root/name)]['sha256'] == down._digest(HERE/name)
                     for name in ('deep256_prefill_share.patch', 'deep256_prefill_share.hpp')),
                 'different prefill observer')
        if self.TRACK == guard.STEP:
            overlays = ('deep256_step_generator.patch', 'deep256_step_tape.patch',
                        'deep256_step_dispatch.patch', 'deep256_step_dispatch.hpp', STAMP.name)
            need(m['inputs'][str(stage/'prefill.cpp')]['sha256'] == PREFILL_SOURCE and
                 m['inputs'][str(stage/'step_tape.hpp')]['sha256'] == STEP_TAPE and
                 m['outputs'][str(stage/'generate.cpp')]['sha256'] == STEP_SOURCE and
                 all(m['inputs'][str(root/name)]['sha256'] == down._digest(HERE/name) for name in overlays),
                 'different step observer')
        for role, pin in approved.items():
            binary = stage/('strata-'+role)
            guard.owned(binary, mode=0o500)
            output = m['outputs'][str(binary)]
            need(output['realpath'] == str(binary) and output['sha256'] == pin, 'different verifier image')
        return m, down._digest(path), approved


VERIFIER = Images(91, guard.VERIFIER, HERE/'deep256_verifier.sha256', (89, guard.ENGINE),
    '610e489a4f06c3d1c52072029050383c30cdf76b64c2906075ebbd3c5e3acf14',
    'eb621aabbf1dda352f09a5943aa5bf17be13a3f1ffc711288750e606350fffaa',
    '44a33dc236488e7b275c277150e7c554fafee087c8fa212a582b4a33b71b9bbb',
    'f805a99ccc2f6a4f29b5203fd7d67a59eff08cb3afee12e0dd102c610be11060')
PREFILL = Images(93, guard.PREFILL, HERE/'deep256_prefill_share.sha256', (91, guard.VERIFIER),
    '05cb3f52904a01910fdd73a341c6696c260a800c93329b0c41abc4788cb3605c',
    'b850960f6a6ddf7fe7f91db0015a1e83155f1b86928230705f8ebdbbb2b3f27d',
    '2f68cc60a44249e00a2d0f72f7cc664ed52ebea33eed56a204250bfb8e2c9e55',
    '46a31e1987cb5226e58569175f1ad328a8ff5b4fb3ef8679586cd6b808ef5b7c')
STEP = Images(95, guard.STEP, HERE/'deep256_verifier_step.sha256', (93, guard.PREFILL),
    '206aec9174d1866d08c62862f65aa36e3129ad36f82fbd09eab7d1dd03fe1da5',
    '2380ccfe64c34e157f74654c96e39313b033239826a4df0ecbe235b14db4f60a',
    'a450160e2f2d1d9ec0da4b51bacddeb3b60089c26e23811643d7697b93892848',
    '789069974662bd94285aa776f5d9516c8c721b1a1a83675a7417d1230bf0e23c')
