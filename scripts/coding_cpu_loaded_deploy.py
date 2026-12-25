"""Independent, read-only deployment attestation for the loaded accept qualification.

prepare seals the approved two-way change before installation; bind pins the
new router while stock IQ3 still owns the GPU. The campaign and context child
inherit LOADED_ACCEPT_BINDING and LOADED_ACCEPT_BINDING_SHA256. No command
here selects a model, starts a service, or modifies a deployment file.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import stat

import coding_cpu_guard as g

SOURCE = Path(__file__).resolve().parent
FORWARD = g.BASE / 'picker-loaded-accept-v2'
RETURN = g.BASE / 'picker-loaded-accept-return-v2'
PREVIOUS = g.BASE / 'picker-iq3-socket-v1/release.json'
ALLOWED = {'quality-runtime.py', 'switch-engine.sh', 'handoff_resources.py', 'picker-local.py',
           'picker_local_native.py', 'picker_library.py', 'context-router.py'}
ENV = 'LOADED_ACCEPT_BINDING'


def regular(p, *, mode=None):
    st = p.stat()
    g.need(p.resolve(strict=True) == p and stat.S_ISREG(st.st_mode) and
           (mode is None or (st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == mode)),
           'unexpected path/owner/mode: '+str(p))
    return stat.S_IMODE(st.st_mode)


def private(p):
    st = p.stat()
    g.need(p.resolve(strict=True) == p and p.parent == g.BASE and stat.S_ISDIR(st.st_mode) and
           st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700, 'invalid private evidence directory')
    return p


def seal(path, obj):
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL, 0o400), 'wb') as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())


def router():
    u = g.units(g.ROUTER)[g.ROUTER]; binding = g.binding(u)
    pid, ticks, _ = g._router_source(u, binding)
    proc = Path('/proc') / str(pid)
    script = g.APP / 'scripts/context-router.py'
    g.need((proc/'cmdline').read_bytes().split(b'\0')[1:2] == [os.fsencode(script)], 'unexpected router command')
    return dict(binding=binding, pid=pid, start_ticks=ticks, script_sha256=g.sha(proc/'root'/script.relative_to('/')),
                boot=g.BOOT.read_text().strip())


def stock_listener(engine):
    bundle = Path.home()/'.local/share/strata/terminal/0.1.45.3'
    source = bundle/'serve/server.py'
    rows = g.sockets(listener=8080)
    g.need(len(rows)==1 and rows[0].evidence=='reported' and len(rows[0].owners)==1, 'ambiguous stock listener')
    row, = rows; (pid, fd), = row.owners; proc = Path('/proc')/str(pid); ticks = g.procstat(pid)[0]
    view = proc/'root'/source.relative_to('/')
    g.need(g.inside(g.pidgroup(pid), engine['group']) and os.readlink(proc/'fd'/str(fd))==f'socket:[{row.inode}]'
           and (proc/'cwd').resolve(strict=True)==bundle and b'serve.server' in (proc/'cmdline').read_bytes().split(b'\0')
           and os.readlink(proc/'ns/mnt')==os.readlink('/proc/self/ns/mnt')
           and os.path.samestat(source.stat(), view.stat()) and not os.path.lexists(view.with_name('coding_cpu_accept_emit.py')),
           'stock listener has an unexpected launch or mount override')
    digest = g.sha(view)
    g.need(digest=='d3c615f50cbfee032968a059aca039c1771abd6f8c077829f8f8fc6791b3cf97'
           and g.procstat(pid)[0]==ticks, 'stock server revision or process changed')
    return dict(pid=pid,start_ticks=ticks,fd=fd,inode=row.inode,cookie=row.cookie,server_sha256=digest)


def stock(directory):
    c = g.Campaign(directory, initial_preset=g.IQ)
    with g.locks(shared_switch=False):
        c.router = c._router_listener(); c.key = g.load(g.IQ_PRESET)['api_key']; c.engine, _ = c._stable(g.IQ)
        c._metadata(g.IQ); c._confirm_free_gpu(); r = router()
        g.need(c.router == r['binding'], 'router generation drift')
        models = sorted(x['id'] for x in c._http(8090, '/v1/models')['data'])
        conn = http.client.HTTPConnection('127.0.0.1', 8090, timeout=10)
        try:
            conn.request('GET', '/', headers={'Connection':'close'})
            with conn.getresponse() as resp:
                html = resp.read(1 << 20)
                g.need(resp.status == 200 and 0 < len(html) < 1 << 20 and b'iq3-accept-qual' not in html and
                       'iq3-accept-qual' not in models, 'picker page or model listing exposes campaign selection')
        finally:
            conn.close()
        return dict(engine=c.engine, listener=stock_listener(c.engine), router=r, models=models,
                    ui_sha256=hashlib.sha256(html).hexdigest(), boot_config=g.boot_config())


def verified(hashes, modes):
    for k, v in hashes.items():
        p = Path(k); actual_mode = regular(p)
        g.need((k not in modes or actual_mode == modes[k]) and g.sha(p) == v, 'deployment input drift: '+k)


def prepare(session, admission):
    private(admission); session.mkdir(mode=0o700); private(session)
    result = g.load(admission/'result.json'); g.need(result['status']=='admitted', 'missing idle admission')
    original = g.load(admission/'admission-inputs.json'); modes = {k:regular(Path(k)) for k in original}
    # The prebuild admission includes the predecessor runner. Only the benchmark
    # implementation may be replaced before its new freeze; fixtures, held-out
    # jobs, evaluators, unit files and generation recipes must not move with it.
    for name, admitted in g.load(admission/'freeze.json')['sha256'].items():
        p = Path(name)
        if p.parent == SOURCE and (p.name == 'bench-coding-cpu.py' or p.name.startswith('coding_cpu_')):
            continue
        g.need(g.sha(p) == admitted, 'frozen workload or recipe changed since admission: '+name)
        if p != g.IQ_CFG:  # Regenerated by the stock return; verified in the listener's view.
            original[name] = admitted
    for name in ('result.json','admission-inputs.json','freeze.json','guard.jsonl'):
        p = admission/name; original[str(p)] = g.sha(p)
    verified(original, modes)
    common = {str(PREVIOUS):g.sha(PREVIOUS)}; before = original.copy(); after = original.copy()
    predecessor = PREVIOUS; forward_rows = None
    for rev in (FORWARD, RETURN):
        private(rev); manifest = rev/'release.json'; regular(manifest, mode=0o400); release = g.load(manifest)
        files = release['files']; g.need(files and files.keys() <= ALLOWED and
            release['predecessor_sha256'] == g.sha(predecessor), 'unexpected picker release link/file set')
        if forward_rows is None:
            forward_rows = files
        else:
            g.need(files.keys() == forward_rows.keys(), 'incomplete removal release')
        common[str(manifest)] = g.sha(manifest)
        auxiliary = release['auxiliary']
        g.need(auxiliary.keys() == {'campaign_authority.py','install.py','authority_check.py','router_check.py'}, 'unexpected release helpers')
        for name, digest in auxiliary.items():
            helper = FORWARD/name; regular(helper)
            g.need(g.sha(helper) == digest, 'release helper drift: '+name)
            common[str(helper)] = digest
        for name, row in files.items():
            p = rev/'staging'/name; regular(p); common[str(p)] = g.sha(p)
            targets = (SOURCE/name, g.APP/'scripts'/name)
            g.need(row['modes'] == {str(t):modes[str(t)] for t in targets}, 'target mode mismatch: '+name)
            g.need(row['sha256'] == common[str(p)] and row['before_sha256'] != row['sha256'], 'invalid staged bytes: '+name)
            for tree in (SOURCE, g.APP/'scripts'):
                k = str(tree/name)
                if rev == FORWARD:
                    g.need(original[k] == row['before_sha256'], 'forward release does not match deployed file: '+k)
                    after[k] = row['sha256']
                else:
                    g.need(after[k] == row['before_sha256'] and original[k] == row['sha256'], 'removal is not byte-exact: '+k)
        predecessor = manifest
    state = stock(session)
    g.need(state['engine'] == result['engine'] and state['router']['binding'] == result['router'], 'pre-install generation drift')
    seal(session/'prepared.json', dict(before=before, after=after, modes=modes, common=common, stock=state))


def deployment_receipt(session, direction, prep, source_router, now):
    path = session/f'picker-{direction}.json'; regular(path)
    receipt = g.load(path)
    g.need(receipt['passed'] is True and receipt['direction'] == direction and
           receipt['engine'] == now['engine'] and receipt['router_after'] == now['router']['binding'] and
           receipt['router_before'] == source_router and receipt['boot'] == now['router']['boot'] and
           all(receipt[field] == prep['common'][str(rev/'release.json')] for field,rev in
               (('forward_sha256',FORWARD),('return_sha256',RETURN))), 'release receipt does not match live generations')
    return path


def bind(session):
    path = private(session)/'prepared.json'; regular(path, mode=0o400); prep = g.load(path)
    verified(prep['after'] | prep['common'], prep['modes']); now = stock(session); old = prep['stock']
    g.need(all(now[k] == old[k] for k in ('engine','ui_sha256','models','boot_config')) and
           now['router']['boot'] == old['router']['boot'] and now['router']['binding']['invocation'] != old['router']['binding']['invocation'] and
           now['router']['script_sha256'] == prep['after'][str(g.APP/'scripts/context-router.py')], 'installed stock surface/generation mismatch')
    receipt = deployment_receipt(session, 'install', prep, old['router']['binding'], now)
    seal(session/'bound.json', dict(prepared_sha256=g.sha(path), installed_sha256=g.sha(receipt), router=now['router']))


def campaign_inputs():
    path = Path(os.environ[ENV]); private(path.parent); regular(path, mode=0o400)
    g.need(path.name=='bound.json' and g.sha(path) == os.environ[ENV+'_SHA256'], 'deployment binding drift')
    bound = g.load(path); p = path.with_name('prepared.json'); regular(p, mode=0o400)
    g.need(g.sha(p)==bound['prepared_sha256'] and router()==bound['router'], 'router or release generation changed')
    prep = g.load(p); installed = path.with_name('picker-install.json')
    hashes = prep['after'] | prep['common'] | {str(installed):bound['installed_sha256']}
    verified(hashes, prep['modes'])
    return hashes | {str(p):g.sha(p),str(path):g.sha(path)}


def removal(session, result):
    """Installation may be removed on the admitted incumbent or the measured return only."""
    private(session); regular(session/'bound.json',mode=0o400)
    bound = g.load(session/'bound.json')
    prep = g.load(session/'prepared.json'); expected = prep['stock']['engine']
    if result is not None:
        private(result.parent); regular(result)
        report = g.load(result); cleanup = report.get('cleanup') or {}
        if cleanup.get('restored') is True:
            g.need(cleanup['actual_preset']==g.IQ and cleanup['owned_work_drained'] and cleanup['locks_free']
                   and cleanup['router']==bound['router']['binding'] and cleanup['boot']==bound['router']['boot']
                   and (cleanup.get('verified_answer') or {}).get('answer')=='7', 'missing campaign stock cleanup')
            expected = cleanup['generation']
            child = report.get('context_probe') or {}
            if child.get('cleanup'):
                c = child['cleanup']
                g.need(c.get('restored') is True and c['generation']==expected and c['router']==cleanup['router']
                       and c['actual_preset']==g.IQ and c['locks_free'] and c['owned_work_drained'],
                       'context child did not release the returned stock generation')
    now = stock(session)
    g.need(now['engine']==expected and now['router']==bound['router'] and now['boot_config']==prep['stock']['boot_config'],
           'campaign does not own removal generation')
    seal(session/'remove-generation.json',dict(engine=expected,router=now['router']['binding'],boot=now['router']['boot']))


def finish(session):
    p = private(session)/'prepared.json'; regular(p, mode=0o400); prep = g.load(p)
    verified(prep['before'] | prep['common'], prep['modes']); now = stock(session); old = prep['stock']
    auth = g.load(session/'remove-generation.json')
    g.need(now['engine']==auth['engine'] and now['router']['boot']==auth['boot'] and
           now['router']['binding']!=auth['router'], 'generation changed during release removal')
    g.need(all(now[k] == old[k] for k in ('ui_sha256','models','boot_config')) and now['router']['boot'] == old['router']['boot'] and
           now['router']['script_sha256']==old['router']['script_sha256'], 'stock surface did not return')
    deployment_receipt(session, 'remove', prep, g.load(session/'bound.json')['router']['binding'], now)
    seal(session/'final-stock.json', now)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='command',required=True)
    for name in ('prepare','bind','removal','finish'):
        cmd = sub.add_parser(name); cmd.add_argument('session',type=Path)
        if name=='prepare': cmd.add_argument('admission',type=Path)
        if name=='removal': cmd.add_argument('--result',type=Path)
    args = parser.parse_args()
    if args.command=='prepare': prepare(args.session,args.admission)
    elif args.command=='bind': bind(args.session)
    elif args.command=='removal': removal(args.session,args.result)
    else: finish(args.session)
