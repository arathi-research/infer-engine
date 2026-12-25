"""Offline loaded-gate, cleanup and prefix checks. No managed sockets, units or leases."""
from copy import deepcopy
import json
import os
from pathlib import Path
from contextlib import nullcontext
import subprocess
import sys
from tempfile import TemporaryDirectory

from types import SimpleNamespace
from unittest.mock import patch
from coding_cpu_audit import reconcile
import coding_cpu_guard as g
import coding_cpu_loaded as loaded
from coding_cpu_qualification_check import _panel
from coding_cpu_transition import QualificationTransitions


def _fixture():
    screen,_ = _panel()
    rows = screen[:2]
    router = dict(invocation='a'*32,unit=g.ROUTER,group='/r',inode=120)
    stock = dict(server_sha256=loaded.STOCK_SHA, native=dict(sha256=loaded.NATIVE_SHA,argv_sha256='f'*64))
    admission = dict(original=dict(engine=dict(invocation='5'*32),router=router),revision=stock)
    for i,row in enumerate(rows):
        selection,guard = row['selection'],row['guard']
        gen = selection['generation']
        gen.update(unit=g.engine_unit(g.ACCEPT),group='/candidate',inode=140)
        selection['terminal'].update(preset=g.ACCEPT,sha256='9'*64)
        selection.update(preset=g.ACCEPT,switched=not i)
        selection['warm']['model']=g.MODELS[g.ACCEPT]
        listener = dict(pid=443,start_ticks=553,netns='net:[10]',group='/candidate')
        selection['metadata']=dict(slots=[dict(id=k,n_ctx=131072,is_processing=False) for k in range(3)],
               revision=dict(server_sha256=loaded.CANDIDATE_SHA,emitter_sha256=loaded.EMITTER_SHA,
                             native=deepcopy(stock['native']),invocation=gen['invocation'],listener=listener))
        guard.update(preset=g.ACCEPT,start_ns=i+1)
        for job in row['jobs'].values():
            for span in job['intervals']:
                if span['kind']=='writer': span['wire']=g.ACCEPT
        w=guard['windows'][0]; ns=w['request_start_ns']; w['start_ticks']=30
        w['connected'].update(ack_ns=ns-1,local_port=40002,fd=6,inode=83)
        j=dict(evidence_kind='live_fd',purpose='dispatch',grant_id=w['grant_id'],grant_open_ns=w['open_ns'],
               worker_pid=w['pid'],worker_start_ticks=30,backend_start_ticks=553,backend_pid=443,backend_group='/candidate',
               router_invocation=router['invocation'],generation=gen['invocation'],netns='net:[10]',owner_evidence='reported',
               local_loopback=True,peer_loopback=True,reverse_row_present=True,role='backend_accepted',
               inode=80,cookie=580,leg=[8080,40001,10,80,580],up=[40001,8080,11,81,581],down=[8090,40002,12,82,582],
               accept_at_ns=ns+3,receipt_at_ns=ns+4,accept_received_ns=ns+8,received_ns=ns+9,start_ns=ns+10,
               snapshot_end_ns=ns+11,attributed_ns=ns+12)
        guard['accept_evidence']=dict(released=True,degraded=False,duplicates=0,router_losses=0,matched=1,live=1,stale_fd=0,joins=[j])
    return rows, admission


def _revocation(root):
    guard = g.Campaign(root,initial_preset=g.IQ,qualification=True)
    engine = dict(unit=g.engine_unit(g.IQ),invocation='ab'*16)
    guard.original = dict(engine=engine,router={'invocation':'ca'*16})
    guard.router,guard.engine = guard.original['router'],engine
    guard.selected,guard.transition = g.IQ,(g.IQ,g.ACCEPT)
    guard.entry_terminal = guard.terminal = {'transaction':'original'}
    guard.terminals,guard.entry_native_total = {},4
    guard.loaded_accept,guard.admitted,guard.campaign_token = True,True,'fixture-token'
    guard.boot='fixture-boot'
    boot=root/'boot'; boot.write_text(guard.boot)
    closed=[]
    guard.authority=SimpleNamespace(RUN=root,PERMIT=root/'permit',DEPLOY=root/'deploy',
        session=lambda:dict(owner={'pid':os.getpid()},router=guard.router,entry=engine,campaign_dir=str(root)),
        coordinator=lambda pid:dict(pid=pid),authorized=lambda token:token=='fixture-token',
        close_session=lambda:closed.append(True))
    guard._drained=guard._confirm_free_gpu=lambda:None
    guard._boot_unchanged=lambda:True
    guard._router_listener=lambda:guard.router
    guard._stable=lambda preset:(engine,dict(busy=False,switch_error=None))
    guard._terminal_inventory=lambda:{}
    guard._metadata=lambda preset:{'revision':{'server_sha256':loaded.STOCK_SHA}}
    guard._native_count=lambda:4
    with (patch.multiple(g,BOOT=boot,locks=lambda **kw:nullcontext(),receipt=lambda *args:guard.terminal),
          patch.object(g._SocketSample,'run',return_value=[])):
        for refusal in ('permit','candidate','foreign_count'):
            if refusal=='permit': guard.authority.PERMIT.touch()
            if refusal=='candidate': guard.candidate={'invocation':'new'}
            guard._native_count=lambda: 5 if refusal=='foreign_count' else 4
            try: guard._revoke_unmoved()
            except g.GuardError: pass
            else: raise AssertionError('unsafe marker revocation')
            assert not closed
            guard.authority.PERMIT.unlink(missing_ok=True); guard.candidate=None
        guard._native_count=lambda:4
        proof=guard._revoke_unmoved()
        assert proof['revoked'] and not proof['selected'] and not proof['warm_performed'] and closed==[True]


def self_check():
    def denied(fn,*args):
        try: fn(*args)
        except (ValueError,g.GuardError): return
        raise AssertionError('invalid loaded qualification evidence accepted')
    rows,admission = _fixture()
    assert loaded.gate(rows,admission)['passed'] is True
    def reject(change):
        bad=deepcopy(rows); change(bad); denied(loaded.gate,bad,admission)
    reject(lambda r:r[0]['selection']['metadata']['revision'].update(server_sha256=loaded.STOCK_SHA))
    reject(lambda r:r[0]['guard']['accept_evidence']['joins'][0].update(purpose='metadata',evidence_kind='stale_fd'))
    reject(lambda r:r[1]['selection']['generation'].update(invocation='c'*32))
    reject(lambda r:r[0]['guard']['accept_evidence'].update(degraded=True))
    reject(lambda r:r[1]['guard']['accept_evidence']['joins'][0].update(reverse_row_present=False))
    reject(lambda r:r[0]['selection']['metadata']['slots'][1].update(n_ctx=32768))
    reject(lambda r:r[1]['guard']['accept_evidence']['joins'][0].update(accept_at_ns=1))
    bad=deepcopy(rows); bad[0]['jobs']['C02'].update(passed=False,files_correct=False,failure='wrong_answer')
    assert loaded.gate(bad,admission)['passed'] is False
    bad=deepcopy(rows); bad[1]['guard']['max_processing_slots']=1
    assert loaded.gate(bad,admission)['D_processing_overlap'] is False
    assert not loaded.returned(admission,{}) and not loaded.returned(admission,{'restored':True,'actual_preset':g.IQ})
    policy=QualificationTransitions(loaded_accept=True)
    denied(policy.before_prepare,g.IQ,g.ACCEPT)
    policy.prepared(g.IQ,g.IQ,{'invocation':'old'},{'invocation':'old','preset':g.IQ,'passed':True})
    denied(policy.authorize); denied(policy.before_prepare,g.IQ,g.SC)
    policy.step=1
    denied(policy.before_prepare,g.ACCEPT,g.SC); denied(policy.before_prepare,g.ACCEPT,g.IQ)
    policy.begin_return(); policy.before_prepare(g.ACCEPT,g.IQ); denied(policy.authorize)
    p=subprocess.Popen([sys.executable,'-I','-c','pass']); p.wait(timeout=5)
    assert not loaded.coordinator_alive(p.pid,1) and not loaded.coordinator_alive(os.getpid(),g.procstat(os.getpid())[0]+1)
    with TemporaryDirectory() as temp:
        _revocation(Path(temp))
        root=Path(temp); journal=root/'guard.jsonl'
        with journal.open('w') as out:
            def event(name, **data): out.write(json.dumps(dict(event=name,at_ns=1,**data))+'\n')
            event('switch_post',target=g.ACCEPT)
            for row in rows:
                event('prepared',**row['selection'])
                guard=row['guard']
                event('batch_open',**{k:guard[k] for k in ('start_ns','arm','preset','invocation','terminal')})
                for w in guard['windows']:
                    event('worker',pid=w['pid']); event('request_open',pid=w['pid']); event('request_close',pid=w['pid'])
                for j in guard['accept_evidence']['joins']: event('backend_accept_matched',**j)
                event('batch_closed',**guard)
        length=journal.stat().st_size
        cp=reconcile(root,rows,None,prefix_bytes=length)
        assert cp['verified'] and not reconcile(root,rows,{} )['verified']
        with journal.open('a') as out: event('finished',restored=False)
        assert reconcile(root,rows,None,prefix_bytes=length)==cp
        assert not reconcile(root,rows,None,prefix_bytes=journal.stat().st_size)['verified']
