"""Independent, read-only evidence checks for the private loaded IQ3 qualification."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re

import coding_cpu_guard as g
import coding_cpu_score as score

STOCK_SHA = 'd3c615f50cbfee032968a059aca039c1771abd6f8c077829f8f8fc6791b3cf97'
CANDIDATE_SHA = 'd987d2f48c71836088b6651db51fc0815ed783a583a7347e5144efdf0019a944'
EMITTER_SHA = '30bd13fd9ce7244c84b66e05857eb6f2cdb8128f9f2c383437999bcdd42fc43c'
NATIVE_SHA = 'cce5e96d031ca5b4e0e3dc83c0031ca5ca12c2abd5b76a9e662a00b5b03a1bd6'
BUNDLE = Path.home() / '.local/share/strata/terminal/0.1.45.3'
SERVER = BUNDLE/'serve/server.py'
EMITTER = SERVER.with_name('coding_cpu_accept_emit.py')
MODE = 'loaded_accept_qualification'
GATE = dict(cells=['screen/C/17','screen/D/17'], required_files_and_behavior_per_cell=3,
            context_per_slot=131072, slots_per_cell=3, minimum_authenticated_dispatch_joins_per_cell=1,
            require_intact_receivers=True, require_same_candidate_generation=True,
            minimum_overlapping_D_processing_slots=2, candidate_server_sha256=CANDIDATE_SHA,
            emitter_sha256=EMITTER_SHA, stock_server_sha256=STOCK_SHA, native_sha256=NATIVE_SHA,
            negative='stop and guarded return to stock; no SC4 or context',
            adoption='scorer grants D, no paired correctness loss, holdout D/C <= 0.90, no timing sensitivity')


def authority():
    from coding_cpu_loaded_deploy import FORWARD, campaign_inputs
    path = FORWARD/'campaign_authority.py'
    g.need(campaign_inputs()[str(path)] == g.sha(path), 'unbound campaign authority module')
    spec = importlib.util.spec_from_file_location('campaign_authority', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def coordinator_alive(pid, ticks):
    try:
        return g.procstat(pid)[0] == ticks and (Path('/proc')/str(pid)).stat().st_uid == os.getuid()
    except (FileNotFoundError, ProcessLookupError):
        return False


def control_descendant(pid, coordinator_ticks):
    """Only the canonical, synchronously leased switch child and its fixed probe commands."""
    scripts = g.APP/'scripts'
    current = pid
    chain = []
    switch = False
    for depth in range(8):
        if current == os.getpid():
            if switch and coordinator_alive(current, coordinator_ticks) and all(
                    g.procstat(p)[0] == ticks for p,ticks in chain):
                return chain[0][1]
            return None
        node = Path('/proc')/str(current)
        if current <= 1 or node.stat().st_uid != os.getuid():
            return None
        stat = (node/'stat').read_bytes().rsplit(b') ',1)[1].split()
        chain.append((current,int(stat[19])))
        argv = [os.fsdecode(s) for s in (node/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')]
        exe = Path(os.readlink(node/'exe'))
        if exe == Path('/usr/bin/bash') and argv[1:2] == [str(scripts/'switch-engine.sh')] and '--switch-lease' in argv:
            if depth == 0 or switch:
                return None
            switch = True
        elif exe.samefile('/usr/bin/python3') and argv[1:2] == ['-B'] and len(argv)>3 and not switch:
            if not (argv[2]==str(scripts/'quality-runtime.py') and argv[3] in
                    ('picker-incoming','picker-outgoing','picker-monitor','picker-settle') or
                    argv[2]==str(scripts/'picker-local.py') and argv[3] in ('idle','start','stop')):
                return None
        else:
            return None
        current = int(stat[1])
    return None


def process_revision(preset, engine, terminal, cfg):
    """Measure the listener's actual process view, not the install tree or public model name."""
    candidate = preset == g.ACCEPT
    g.need(preset in (g.IQ, g.ACCEPT) and engine['unit'] == g.engine_unit(preset) and
           g.binding(g.units(engine['unit'])[engine['unit']]) == engine, 'wrong IQ3 revision unit')
    row, = g.sockets(listener=8080)
    g.need(row.evidence == 'reported' and row.state == 'LISTEN' and row.uid == os.getuid() and
           row.inode and row.cookie, 'missing identified IQ3 listener')
    (pid, fd), = row.owners
    proc = Path('/proc')/str(pid)
    ticks = g.procstat(pid)[0]
    group = g.pidgroup(pid)
    g.need(g.inside(group, engine['group']) and g._socket_fds(pid, row.inode, [fd]), 'unowned revision listener')
    view = lambda p: proc/'root'/p.relative_to('/')
    module_sha = g.sha(view(SERVER))
    g.need(module_sha == (CANDIDATE_SHA if candidate else STOCK_SHA), 'wrong listener server revision')
    net, mnt = (os.readlink(proc/'ns'/n) for n in ('net','mnt'))
    g.need(net == os.readlink('/proc/self/ns/net'), 'revision listener in unexpected network namespace')
    listener = dict(pid=pid, start_ticks=ticks, group=group, netns=net, mntns=mnt, fd=fd, inode=row.inode, cookie=row.cookie)
    raw = Path(terminal['path']).read_bytes()
    g.need(hashlib.sha256(raw).hexdigest() == terminal['sha256'], 'revision terminal changed')
    inc = json.loads(raw)['incoming']
    if candidate:
        g.need(all(inc['listener'][k] == v for k,v in listener.items()) and inc['group'] == engine['group'] and
               inc['group_inode'] == engine['inode'] and inc['revision'] == module_sha and
               inc['modules'] == {'server':dict(path=str(SERVER),sha256=module_sha),
                                  'emitter':dict(path=str(EMITTER),sha256=EMITTER_SHA)} and
               g.sha(view(EMITTER)) == EMITTER_SHA and mnt != os.readlink('/proc/self/ns/mnt'),
               'candidate imports/listener generation or private mount missing')
        stock = g.load(g.IQ_CFG)
        g.need(all(cfg[k] == stock[k] for k in ('args','tokenizer','vision','gpu','model_name','cwd')) and
               cfg['host'] == '127.0.0.1', 'candidate effective recipe differs from stock')
        for path in (SERVER, EMITTER):
            mounts = [(Path(f[4]), f[5].split(',')) for line in (proc/'mountinfo').read_text().splitlines()
                      if (f := line.split()) and path.is_relative_to(f[4])]
            mount, options = max(mounts, key=lambda m: len(m[0].parts))
            g.need('ro' in options and mount.is_relative_to(BUNDLE), 'candidate import is not a read-only bundle mount')
    else:
        g.need(os.path.samefile(SERVER, view(SERVER)) and not os.path.lexists(view(EMITTER)) and
               not any(Path(f[4]).is_relative_to(BUNDLE) for line in (proc/'mountinfo').read_text().splitlines()
                       if (f := line.split())), 'stock has candidate module or private bundle mount')
        g.need((proc/'cwd').resolve(strict=True) == BUNDLE and b'serve.server' in (proc/'cmdline').read_bytes().split(b'\0') and
               mnt == os.readlink('/proc/self/ns/mnt'), 'stock listener import path or mount namespace differs')
    # Compare effective native binary and arguments across admission, candidate and return.
    # Only a digest of native argv is persisted. Never read/export front-end auth or payloads.
    native = []
    for p in g._socket_members(engine['group']):
        node = Path('/proc')/str(p)
        exe = os.readlink(node/'exe')
        if Path(exe).name != 'strata':
            continue
        start = g.procstat(p)[0]
        argv = (node/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')[1:]
        g.need(g.sha(node/'exe') == NATIVE_SHA and g.procstat(p)[0] == start and g.inside(g.pidgroup(p),engine['group']),
               'unidentified or changed native worker')
        g.need(b'--resident-experts' in argv and b'--vision' in argv and all(
               argv.count(k) == 1 and argv[argv.index(k)+1] == v for k,v in
               ((b'--kv',b'int8'),(b'--vram-reserve-mib',b'1280'),(b'--max-context',b'131072'))),
               'native effective IQ3 expert/KV/vision/context arguments differ')
        native.append(dict(pid=p, start_ticks=start, sha256=NATIVE_SHA,
                           argv_sha256=hashlib.sha256(b'\0'.join(argv)).hexdigest()))
    worker, = native
    g.need(worker['pid'] in [int(p) for p in g.cmd('nvidia-smi','--id=0','--query-compute-apps=pid',
           '--format=csv,noheader,nounits').splitlines()] and g._socket_fds(pid,row.inode,[fd]) and
           g.procstat(pid)[0] == ticks and g.binding(g.units(engine['unit'])[engine['unit']]) == engine,
           'revision listener/GPU generation lost')
    return dict(server_sha256=module_sha, emitter_sha256=EMITTER_SHA if candidate else None,
                native=worker, listener=listener, invocation=engine['invocation'])


def assert_candidate(selection, admission):
    g.need(not any(slot['is_processing'] for slot in g.clean_slots(selection['metadata']['slots'])),
           'candidate did not expose three idle 131072-token slots')
    revision = selection['metadata']['revision']
    g.need(selection['preset'] == g.ACCEPT and selection['generation']['unit'] == g.engine_unit(g.ACCEPT) and
           selection['terminal']['preset'] == g.ACCEPT and selection['warm']['model'] == g.MODELS[g.IQ] and
           selection['terminal']['invocation'] == selection['generation']['invocation'] == revision['invocation'] and
           revision['server_sha256'] == CANDIDATE_SHA and revision['emitter_sha256'] == EMITTER_SHA and
           revision['native']['sha256'] == NATIVE_SHA and revision['native']['argv_sha256'] ==
           admission['revision']['native']['argv_sha256'] and admission['revision']['server_sha256'] == STOCK_SHA,
           'wrong candidate runtime or effective native process')


def accept_witnesses(row, router, *, required=True):
    """Validate raw, journal-reconciled joins against closed writer transport spans."""
    guard, s = row['guard'], row['selection']
    ev = guard['accept_evidence']
    g.need(ev['released'] is True and ev['degraded'] is False and ev['router_losses'] == 0 and
           ev['matched'] == len(ev['joins']) == ev['live'] + ev['stale_fd'], 'missing/degraded accept or route evidence')
    seen = set()
    by_grant = {}
    g.need(ev['duplicates'] == 0, 'ambiguous duplicate backend accept')
    counts = {'live_fd':0, 'stale_fd':0}
    windows = {w['grant_id']:w for w in guard['windows']}
    listener = s['metadata']['revision']['listener']
    for j in ev['joins']:
        if j['purpose'] != 'dispatch':
            g.need(j['purpose'] == 'metadata' and j['evidence_kind'] == 'stale_fd', 'invalid route purpose')
            continue
        w = windows[j['grant_id']]
        c = w['connected']
        a,u,d = j['leg'],j['up'],j['down']
        g.need(j['reverse_row_present'] is True and j['owner_evidence'] == 'reported' and
               j['role'] == 'backend_accepted' and j['local_loopback'] and j['peer_loopback'] and
               j['generation'] == guard['invocation'] and j['router_invocation'] == router['invocation'] and
               j['backend_pid'] == listener['pid'] and j['backend_start_ticks'] == listener['start_ticks'] and
               j['netns'] == listener['netns'] and j['backend_group'] == listener['group'] and
               j['worker_pid'] == w['pid'] and j['worker_start_ticks'] == w['start_ticks'] and
               j['grant_open_ns'] == w['open_ns'] and tuple(d[:2]) == (8090,c['local_port']) and
               tuple(a[:2]) == (8080,u[0]) and u[1] == 8080 and tuple(a[3:]) == (j['inode'],j['cookie']) and
               all(len(leg)==5 and leg[2]>=0 and min(leg[3:])>0 for leg in (a,u,d)) and
               all(len({a[k], u[k], d[k], c[key]}) == 4 for k,key in ((3,'inode'),(4,'cookie'))) and
               c['ack_ns'] <= w['request_start_ns'] <= min(j['accept_at_ns'],j['receipt_at_ns']) and
               max(j['accept_at_ns'],j['receipt_at_ns']) <= w['transport_end_ns'] and
               j['accept_at_ns'] <= j['accept_received_ns'] <= j['start_ns'] and
               j['receipt_at_ns'] <= j['received_ns'] <= j['start_ns'] <= j['snapshot_end_ns'] <= j['attributed_ns'] <= w['close_ns'],
               'accept does not join authenticated listener, route, worker and writer chronology')
        identity = j['evidence_kind'], j['cookie']
        g.need(identity not in seen, 'duplicate accept witness')
        seen.add(identity)
        counts[identity[0]] += 1
        g.need(by_grant.setdefault(w['grant_id'],j['cookie']) == j['cookie'], 'multiple dispatch accepts for one grant')
    counts['distinct_dispatch_accepts'] = len(set(by_grant.values()))
    g.need(not required or seen, 'no authenticated accept for writer dispatch')
    return counts


def gate(rows, admission):
    g.need([(r['phase'],r['arm'],r['seed']) for r in rows] == [('screen','C',17),('screen','D',17)],
           'not the sealed C17/D17 gate prefix')
    first = rows[0]['selection']
    proofs = []
    for i,r in enumerate(rows):
        score.qualification_cell(r, loaded_accept=True)
        selection = r['selection']
        assert_candidate(selection, admission)
        g.need(selection['generation'] == first['generation'] and selection['terminal'] == first['terminal'] and
               selection['switched'] is (i == 0), 'mixed or reused candidate generations')
        proofs.append(accept_witnesses(r, admission['original']['router']))
    solves = [sum(j['passed'] and j['files_correct'] for j in r['jobs'].values()) for r in rows]
    overlap = score._request_overlap(rows[1])
    return dict(passed=solves == [3,3] and overlap, verified_solves=solves, D_processing_overlap=overlap,
                writer_accepts=proofs, generation=first['generation'], terminal_sha256=first['terminal']['sha256'],
                router=admission['original']['router'])


def returned(admission, cleanup):
    if not admission or not cleanup:
        return False
    r = cleanup.get('revision') or {}
    return (cleanup.get('actual_preset') == g.IQ and cleanup.get('restored') is True and
            cleanup.get('session_closed') is True and r.get('server_sha256') == STOCK_SHA and r.get('emitter_sha256') is None
            and r.get('invocation') == (cleanup.get('generation') or {}).get('invocation') != admission['original']['engine']['invocation']
            and (r.get('native') or {}).get('sha256') == NATIVE_SHA and (r.get('native') or {}).get('argv_sha256') ==
            admission['revision']['native']['argv_sha256'])
