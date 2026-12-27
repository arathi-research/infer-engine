"""Inspect SM86 images before granting a probe access to CUDA. No device API here."""
from collections import Counter
import hashlib
from pathlib import Path
import re
import shutil

import deep256_campaign_down as down
from deep256_panel import need

FUSED = dict(stock='native_gu_fused_kernelILi23EE', alternate='native_gu_fused_kernelILin23EE',
             down='native_down_lds_kernelILi12EE')


def _resources(text, fragments):
    device = False
    current = None
    result = {}
    for line in text.splitlines():
        if m := re.fullmatch(r'\s*arch\s*=\s*(\w+)\s*', line):
            device = m[1] == 'sm_86'
            current = None
        elif m := re.fullmatch(r'\s*Function\s+(\S+):\s*', line):
            current = None
            if device:
                for name, part in fragments.items():
                    if part in m[1]:
                        need(current is None and name not in result, 'ambiguous SM86 kernel')
                        current = result[name] = dict(symbol=m[1])
        elif current is not None:
            for k, v in re.findall(r'([A-Z]+(?:\[\d+\])?):\s*(\d+)', line):
                need(k not in current, 'duplicated resource field')
                current[k] = int(v)
    need(result.keys() == fragments.keys() and all({'STACK', 'LOCAL', 'SHARED', 'REG'} <= row.keys() and
         row['REG'] > 0 for row in result.values()), 'incomplete SM86 resources')
    return result


def _body(lines):
    # Track actual register def-use, not consecutive lines: ptxas interleaves rows and tokens.
    reg = re.compile(r'\bR(?:Z|[0-9]+)\b')
    dots, completed = {}, Counter()
    sites, peak = Counter(), -1
    code = hashlib.sha256()
    for line in lines:
        m = down._SITE.match(line)
        if not m:
            continue
        pc, op = int(m[1], 16), m[2]
        need(pc > peak, 'duplicate or misordered instruction address')
        peak = pc
        code.update(line[m.start(2):].strip().encode('ascii'))
        kind = op.partition('.')[0]
        sites[kind] += 1
        operands = line[m.end(2):].partition(';')[0]
        r = reg.findall(operands)
        if op.startswith('IDP.4A'):
            # One multiplicand may be a constant-memory operand (notably in Q4_K down).
            fields = [x.strip().removesuffix('.reuse') for x in operands.split(',')]
            dest, acc = fields[0], fields[-1]
            need(len(fields) == 4 and reg.fullmatch(dest) and dest != 'RZ' and reg.fullmatch(acc),
                 'unrecognized integer dot')
            sites['dp4a'] += 1
            if op == 'IDP.4A.S8.S8':
                sites['signed_dp4a'] += 1
            previous = dots.pop(acc, 0)
            if dest in dots:
                completed[dots.pop(dest)] += 1
            dots[dest] = previous + 1
        elif r and not kind.startswith(('ST', 'BAR', 'BRA', 'JMP', 'ISETP', 'FSETP')):
            if kind in ('IADD3', 'IMAD') and len({x for x in r[1:] if dots.get(x) == 4}) == 2:
                sites['join_four'] += 1
            if r[0] in dots:
                completed[dots.pop(r[0])] += 1
    completed.update(dots.values())
    need(peak >= 0 and sum(k*v for k, v in completed.items()) == sites['dp4a'], 'incomplete SASS accounting')
    return dict(instructions_sha256=code.hexdigest(), sites=sum(v for k, v in sites.items()
                if k not in ('dp4a', 'signed_dp4a', 'join_four')),
                chains={str(k): v for k, v in sorted(completed.items())},
                **{k: sites[k] for k in ('dp4a', 'signed_dp4a', 'join_four', 'IMMA', 'LDG', 'LDS', 'STS', 'LDL', 'STL')})


def _full_warp(lines):
    # Fmt<23> has 256 weights per block and 8 subblocks. nb * 8 == 80
    # selects the separate 16-lane implementation. At K=2048, nb=8, not 10.
    # Require the actual SM86 compare + branch, not a byte offset or a count
    # over both paths. Labels and registers may differ between the two kernels.
    branch = re.compile(r'ISETP\.NE\.AND (P\d+), PT, R\d+(?:\.reuse)?, 0xa, PT')
    tests = [(i, m[1]) for i, line in enumerate(lines) if (m := branch.search(line))]
    need(len(tests) == 1, 'missing or ambiguous 80-segment guard')
    start, pred = tests[0]
    target = re.compile(r'@!'+pred+r'\s+BRA\s+`\((\.\w+)\)')
    jumps = [m[1]+':' for line in lines[start+1:start+9] if (m := target.search(line))]
    need(len(jumps) == 1, 'unknown 80-segment control flow')
    endpoints = [i for i, line in enumerate(lines) if line.strip() == jumps[0]]
    need(len(endpoints) == 1 and endpoints[0] > start, 'missing subwarp target')
    return _body(lines[start:endpoints[0]])


def lower(lines, resources):
    names = {r['symbol']: role for role, r in resources.items()}
    blocks = {}
    body = None
    for line in lines:
        name = down._section(line)
        if name is not None:
            body = None
            if name in names:
                role = names[name]
                need(role not in blocks, 'duplicate SM86 text section')
                body = blocks[role] = []
        elif body is not None:
            body.append(line)
    need(blocks.keys() == resources.keys(), 'missing SM86 text section')
    result = {}
    for role, body in blocks.items():
        row = dict(resources[role], **_body(body))
        if role in ('stock', 'alternate') and FUSED[role] in row['symbol']:
            row['k2048'] = _full_warp(body)
        result[role] = row
    return result


def fused_sites(rows):
    need(rows.keys() == FUSED.keys() and all(FUSED[role] in r['symbol'] and r['LDG'] and r['LDS']
         for role, r in rows.items()), 'missing grouped kernel or shared staging')
    a, b = rows['stock']['k2048'], rows['alternate']['k2048']
    reductions = 2*sum(range(1, 5))  # two weight rows for each specialization of the 1–4 entry tile
    need(a['instructions_sha256'] != b['instructions_sha256'] and
         a['dp4a'] == a['signed_dp4a'] == b['signed_dp4a'] == b['dp4a'] == 8*reductions and
         a['chains'] == {'8': reductions} and b['chains'] == {'4': 2*reductions} and
         b['join_four'] == reductions, 'no verified independent signed chains at K=2048')


def inspect(owner, obj, fragments, label):
    dump = down._tool('cuobjdump')
    disasm = down._tool('nvdisasm')
    for program in (dump, disasm, Path(__file__).resolve()):
        owner.bind(program)
    raw = owner.call([dump, '--dump-resource-usage', '-arch', 'sm_86', obj])
    resources = _resources(raw.decode(), fragments)
    folder = owner.stage/label
    folder.mkdir(mode=0o700)
    owner.call([dump, '-xelf', 'all', obj], cwd=folder)
    cubins = list(folder.iterdir())
    need(len(cubins) == 1 and cubins[0].name.endswith('.sm_86.cubin'), 'wrong device image')
    cubin = cubins[0]
    full, selected = folder/'image.sass', folder/'selected.sass'
    owner.call([disasm, '-c', '-ndf', cubin], output=full)
    down._emit_sections(full, selected, down._section, {k: v['symbol'] for k, v in resources.items()})
    with selected.open() as stream:
        rows = lower(stream, resources)
    cubin_sha256 = down._digest(cubin)
    full.unlink()
    cubin.unlink()
    selected.chmod(0o400)
    return dict(image=cubin_sha256, kernels=rows), selected


def origin(owner):
    owner.reproduce()
    for rel in ('bin/nvcc', 'bin/cudafe++', 'bin/ptxas', 'bin/fatbinary', 'bin/nvlink', 'nvvm/bin/cicc'):
        owner.bind(owner.cuda/rel)
    owner.bind(owner.sm.parent/'nvcc12-gcc15-compat.hpp')
    need('-DSTRATA_VERIFY_MAX_T=8' in owner.nvcc and '-std=c++20' in owner.nvcc,
         'unapproved verifier width or dialect')
    fixture, target = owner.recipe(down.FIXTURE_SOURCE)
    link = owner.link_recipe('iq_multi_parity', target)
    link[link.index(target)] = str(owner.stage/'probe.o')
    return fixture[:-4], link


def replace_member(owner, obj, original):
    ar = down._tool('ar')
    owner.bind(ar)
    name = 'libstrata_kernels.a'
    installed, new = owner.sm/name, owner.stage/name
    def members(path):
        return owner.call([ar, 't', path]).decode().splitlines()
    def digest(path, member):
        return hashlib.sha256(owner.call([ar, 'p', path, member])).hexdigest()
    order = members(installed)
    need(len(order) == len(set(order)) and obj.name in order and
         digest(installed, obj.name) == owner.bind(original) == down.PINS['engine_object'], 'wrong installed object')
    shutil.copyfile(installed, new)
    owner.call([ar, 'rD', new, obj])
    need(members(new) == order and digest(new, obj.name) == down._digest(obj) != down.PINS['engine_object'] and
         all(digest(new, m) == digest(installed, m) for m in order if m != obj.name), 'unexpected archive difference')
    new.chmod(0o400)
    return new


def link_probe(owner, link):
    binary = owner.stage/(owner.track+'-probe')
    down._output_arg(link, binary)
    owner.call(link)
    binary.chmod(0o500)
    return binary
