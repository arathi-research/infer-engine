"""Offline fixtures for the typed, phase-separated qualification decision."""
from copy import deepcopy
import json

import coding_cpu_score as score


def _panel():
    rows = []
    seq = 0
    for phase, arm, seed, tasks in score.qualification_design():
        iq = arm != 'B'
        warm = 8 if arm == 'D' else 10
        wire = 'strata-iq3' if iq else 'sglang-quality'
        inv = ('1' if iq else '2')*32
        term = dict(passed=True,invocation=inv)
        tags = {}; jobs = {}; windows = []
        units = {}
        start = 10.0
        for k,t in enumerate(tasks):
            seq += 1
            pid = 100+k
            tags[t] = f'{seq:016x}'
            # At one permit the request spans do not overlap; at three, the
            # jobs really issue independent requests covering the same sample.
            opened = start+0.1+(0 if arm=='D' else 2*k)
            closed = opened+1.0
            ns = round(opened*1e9)
            windows.append(dict(grant_id=k+1,pid=pid,open_ns=ns,close_ns=ns+1_000_000_000,
                connected={'at_ns':ns+10,'cookie':seq,'peer_port':8090}, request_start_ns=ns+20,
                transport_end_ns=ns+900_000_000,release_requested_ns=ns+910_000_000))
            receipt = dict(ok=True,exit_code=0,output_truncated=False,stdout='PASS '+t+'\n',
                           input_sha256='f'*64, checks_sha256='a'*64, sandbox_unit=f'quality-qual-check-{seq*2:032x}')
            oracle = dict(receipt, sandbox_unit=f'quality-qual-check-{seq*2+1:032x}')
            for r in (receipt,oracle):
                units[r['sandbox_unit']+'.service']={'cpu_usage_ns':2000}
            heldout = phase=='holdout'; name='smoke' if heldout else {'C02':'tax','C03':'sum','C04':'csv'}[t]
            judge = dict(passed=True, **({'receipt':oracle} if heldout else {'checks':{name:oracle}}))
            ints = [dict(kind='writer',task=t,pid=pid,start=opened,end=closed,wire=wire,backend='gpu'),
                    dict(kind='check',task=t,pid=pid,start=closed,end=closed+.03),
                    dict(kind='judge',task=t,pid=pid,start=closed+.04,end=closed+.08)]
            jobs[t]=dict(task=t,tag=tags[t],pid=pid,arm=arm,seed=seed,start=start,end=start+warm,
                         passed=True,files_correct=True,judge=judge,contract_problems=[],failure=None,
                         infrastructure_invalid=False,safety_violation=False,resource_violation=False,
                         final=json.dumps(dict(task=t,status='complete',result={'check':'PASS '+t})),
                         metrics={'first_writer_content_s':.5,'permit_wait_s':{'gpu':.002,'check':.001}},
                         worker_cpu_s=.1,events=[dict(tool='run_check',name=name,result=receipt)],intervals=ints)
        n = len(tasks)
        ids = list(range(n if arm=='D' else 1))
        g = dict(arm=arm,preset=wire,valid=True,invocation=inv,terminal=term,observed_load_samples=10,
                 actual_primary_requests=n,windows=windows,grant_deferrals=[],slot_samples=10 if iq else 0,
                 check_accounting={'journal_units':units},
                 max_processing_slots=len(ids) if iq else 0,
                 logs=[dict(sha256='a'*64,posts=0 if iq else n,start=0,end=100)],
                 resources=dict(samples=8,min_mem_available_bytes=10<<30,min_gpu_free_mib=650,
                                peak_rolling_paging_bytes=0,peak_gpu_utilization_pct=84))
        if iq:
            g['native_counter']=dict(baseline=10,last_total=n+10,delta=n,grants=n)
            g['slot_proof']=dict(start_ns=10_500_000_000,end_ns=10_600_000_000,processing_ids=ids,
                                 covering_worker_pids=[100+i for i in ids],covering_grant_ids=[1+i for i in ids])
        rows.append(dict(arm=arm,phase=phase,seed=seed,tasks=tasks,tags=tags,selection_verified=True,
                    selection=dict(verified=True,preset=wire,generation={'invocation':inv},terminal=term,
                        warm={'answer':'7','finish_reason':'stop','dispatches':1},selection_to_answer_s=1.0),
                    status='measured',start=start,end=start+warm,warm_s=warm,preparation_to_verdict_s=warm+1,
                    guard=g,jobs=jobs,overlap_check_writer=[],overlap_adviser_writer=[]))
    return [r for r in rows if r['phase']=='screen'],[r for r in rows if r['phase']=='holdout']


def self_check():
    screen,holdout=_panel()
    qual=score.qualification
    assert len(screen+holdout)==15 and sum(len(r['tasks']) for r in screen+holdout)==39
    d=qual(screen,holdout,True)
    assert (d['iq3_permits'],d['model'])==('three_permits','no_clear_winner'), d
    assert d['practical_workflow']['arms']==['B','D'] and d['summaries']['holdout']['D']['valid_instances']==4
    assert d['summaries']['screen']['C']['files_correct']==9
    for verified in (False,None):
        assert qual(screen,holdout,verified)['model']=='insufficient_evidence'
        assert qual(screen,holdout,verified)['iq3_permits']=='inconclusive'
    def mutate(call, *, expected_permits='inconclusive', expected_model='insufficient_evidence'):
        s,h = deepcopy(screen),deepcopy(holdout)
        call(s,h)
        out=qual(s,h,True)
        assert (out['iq3_permits'],out['model'])==(expected_permits,expected_model), out
    mutate(lambda s,h:s.pop(0))
    mutate(lambda s,h:h.append(h[0]))
    for key,val in [('phase','holdout'),('arm','A'),('seed',74),('tasks',tuple(reversed(score.TASKS[17])))]:
        mutate(lambda s,h:s[0].update({key:val}))
    mutate(lambda s,h:h[0]['guard'].pop('native_counter'))
    mutate(lambda s,h:s[0]['jobs']['C02'].update(passed=1))
    mutate(lambda s,h:s[0]['jobs']['C02'].update(final='{"task":"C02","status":"complete","result":{"check":"PASS C02"},"type":"object"}'))
    mutate(lambda s,h:s[0]['jobs']['C02']['events'][0]['result'].pop('input_sha256'))
    mutate(lambda s,h:s[0]['jobs']['C02']['events'][0]['result'].update(sandbox_unit='quality-qual-check-'+'9'*32))
    def hurt_d(s,h):
        r=next(r for r in h if r['arm']=='D')
        r['jobs']['H01'].update(passed=False,files_correct=False,failure='judge')
    mutate(hurt_d,expected_permits='one_permit',expected_model='no_clear_winner')
    def no_solves(s,h):
        for r in s+h:
            for j in r['jobs'].values():
                j.update(passed=False,files_correct=False,failure='judge')
    mutate(no_solves,expected_model='no_clear_winner')
    for field,when in [('request_start_ns',10_550_000_000),('transport_end_ns',10_540_000_000)]:
        def invalid_witness(s,h):
            for r in h:
                if r['arm']=='D':
                    r['guard']['windows'][0][field]=when
        mutate(invalid_witness,expected_model='no_clear_winner')
    def fence_bias(s,h):
        for r in h:
            if r['arm']=='C':
                r['guard']['grant_deferrals']=[dict(start_ns=10_100_000_000,end_ns=11_100_000_000)]*2
                assert score.blocked_fraction(r)==.1  # union, not sum over waiters
    mutate(fence_bias,expected_model='no_clear_winner')
    # Warm seconds for otherwise equal B/C reverse the controlled model decision.
    for a, expected in [('B','stock_sc4'),('C','iq3')]:
        s,h = deepcopy(screen),deepcopy(holdout)
        for r in s+h:
            if r['arm']==a:
                r.update(warm_s=8,end=18)
                for j in r['jobs'].values():
                    j['end']=18
        assert qual(s,h,True)['model']==expected
