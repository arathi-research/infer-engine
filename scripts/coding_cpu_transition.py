"""Fixed transition order and cross-campaign identity binding for the coding qualification."""
import hashlib
import json
from pathlib import Path

from coding_cpu_guard import ACCEPT, GuardError, IQ, SC, need


def require_entry(expected, original, terminal):
    keys = {'boot', 'boot_config', 'router', 'engine', 'terminal'}
    need(isinstance(expected, dict) and set(expected) == keys and original['preset'] == IQ
         and all(expected[k] and expected[k] == original[k] for k in keys - {'terminal'})
         and expected['terminal'] == terminal and terminal['passed'] is True
         and terminal['invocation'] == original['engine']['invocation'],
         'context admission is not the verified returned IQ3 generation')


def _released(old, new, terminal, *, loaded=False):
    """Join the switch's consecutive samples to the *outgoing* and incoming unit generations."""
    path = Path(terminal['path'])
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == terminal['sha256'], 'transition terminal digest changed')
    end = json.loads(raw)
    digest = hashlib.sha256()
    first = last = None
    with path.with_name('observations.jsonl').open('rb') as f:
        for seq, line in enumerate(f, 1):
            digest.update(line)
            obs = json.loads(line)
            receipt = obs['receipt']
            need(receipt['seq'] == seq and receipt['passed'] is True and not receipt['errors']
                 and obs['boot_id'] == terminal['boot'] and all(receipt[k] == end[k] for k in
                 ('transaction', 'owner', 'observer', 'policy_sha256', 'target', 'selection_ns')),
                 'unbound switch observation')
            if first is None:
                first = obs
            last = obs
    need(last is not None and last['receipt']['seq'] == end['seq']
         and last['monotonic'] == end['monotonic'], 'missing terminal switch observation')
    old_unit, new_unit = old['unit'], new['unit']
    was, now = first['units'][old_unit], last['units'][new_unit]
    gone = last['units'].get(old_unit) or {}
    drained = gone.get('ActiveState') == 'inactive' and gone.get('MainPID') == '0' and not gone.get('ControlGroup')
    if loaded and old_unit == 'picker-local.service' and (not gone or gone.get('LoadState') == 'not-found'):
        drained = True  # The independent inode/pidfd drain proof below is mandatory.
    need(was['InvocationID'] == old['invocation'] and was['ControlGroup'] == old['group'] and drained
         and now['ActiveState'] == 'active' and now['InvocationID'] == new['invocation']
         and now['ControlGroup'] == new['group'], 'outgoing release/incoming generation not established')
    need(not any((k == old['group'] or k.startswith(old['group']+'/')) and v.get('populated') != 0
                 for k, v in last['groups'].items()), 'outgoing cgroup has not drained')
    proof = {'from': old['invocation'], 'to': new['invocation'], 'terminal_sha256': terminal['sha256'],
             'observations_sha256': digest.hexdigest(), 'samples': end['seq'], 'outgoing_released': True}
    if loaded:
        from coding_cpu_loaded import CANDIDATE_SHA, STOCK_SHA
        from coding_cpu_loaded_deploy import FORWARD
        from coding_cpu_guard import sha
        inc = end['incoming']
        need(inc['selection_nonce'] and inc['predecessor'] == old and inc['release_revision'] == sha(FORWARD/'release.json') and
             inc['invocation'] == new['invocation'] and
             (terminal['preset'] == SC or inc['revision'] == (CANDIDATE_SHA if terminal['preset'] == ACCEPT else STOCK_SHA)),
             'loaded transition has no revision/selection nonce')
        def pinned(name, checksum):
            data = path.with_name(name).read_bytes()
            need(hashlib.sha256(data).hexdigest() == checksum, 'changed retained '+name)
            return data
        release = json.loads(pinned('release.json', inc['release_sha256']))
        out = json.loads(pinned('outgoing-worker-groups.json', release['outgoing_sha256']))
        samples = [json.loads(s) for s in pinned('settle.jsonl', release['settle_sha256']).splitlines()]
        need(out['campaign_owner'] == old and release['passed'] is True and out['boot_id'] == release['boot_id'] ==
             terminal['boot'] and out['transaction'] == release['transaction'] == terminal['transaction'] and
             out['invocations'][old_unit] == old['invocation'] and out['groups'][old['group']] == old['inode'] and
             out['connected_backend_clients']==0 and out['listeners'].get('8080') and out['gpu_pids'],
             'wrong outgoing generation for release barrier')
        stop = release['stop_monotonic']
        clean = samples[-10:]
        need(len(clean)==10 and release['consecutive']==10 and clean[-1]['sample_complete']==release['settled_monotonic'] <= stop+30,
             'missing bounded ten-sample release')
        previous = stop
        for n, row in enumerate(clean,1):
            gr = row['old_worker_groups']
            need(row['boot_id'] == terminal['boot'] and row['consecutive'] == n and row['stop_monotonic'] == stop and
                 previous <= row['monotonic'] <= row['sample_complete'] <= stop+30 and not row['listeners'] and
                 not row['gpu_pids'] and row['mem_available_bytes'] >= 52 << 30 and
                 set(gr) == set(out['groups']) and all(v['status'] == 'gone' or (v['status'] == 'observed' and
                 v['inode'] == out['groups'][k] and v['populated']==0) for k,v in gr.items()), 'unclean release sample')
            previous = row['sample_complete']
        if old_unit == 'picker-local.service':
            local = release['local_stop']
            need(local['drained'] is True and local['group_state'] in ('removed','empty') and local['pidfds_exited'] and
                 all(local[k] == old[k] for k in ('unit','invocation','group','inode')), 'unproved collected local drain')
        proof.update(release_sha256=inc['release_sha256'], outgoing_sha256=release['outgoing_sha256'],
                     settle_sha256=release['settle_sha256'], clean_samples=10, selection_nonce=inc['selection_nonce'])
    return proof


class QualificationTransitions:
    order = (IQ, SC, IQ)

    def __init__(self, *, loaded_accept=False):
        self.loaded = loaded_accept
        self.returning = False
        if self.loaded:
            self.order = (IQ, ACCEPT, SC, IQ)
        self.step = 0
        self.authorized = False
        self.generation = self.terminal = None
        self.receipts = []

    def authorize(self):
        need(self.step == (1 if self.loaded else 0) and self.generation is not None and not self.authorized and not self.returning,
             'SC4 comparison is not eligible')
        self.authorized = True

    def begin_return(self):
        need(self.loaded and self.generation is not None, 'no loaded campaign to return')
        self.returning = True

    def before_prepare(self, selected, target):
        need(selected == self.order[self.step], 'qualification preset drift')
        if target != selected:
            if self.loaded:
                ok = ((self.step == 0 and target == ACCEPT and not self.returning and self.generation is not None) or
                      (self.step == 1 and target == SC and self.authorized and not self.returning) or
                      (self.step in (1,2) and target == IQ and self.returning))
            else:
                ok = self.step < 2 and self.authorized and target == self.order[self.step+1]
            need(ok, 'outside authorized qualification switch order')

    def prepared(self, previous, target, generation, terminal):
        self.before_prepare(previous, target)
        need(terminal['passed'] is True and terminal['preset'] == target
             and terminal['invocation'] == generation['invocation'], 'unbound transition receipt')
        if self.generation is None or previous == target:
            need(self.generation is None or (self.generation == generation and self.terminal == terminal),
                 'same-preset qualification invocation changed')
        else:
            used = {r[k] for r in self.receipts for k in ('from', 'to')}
            need(generation['invocation'] not in used | {self.generation['invocation']}
                 and terminal['transaction'] != self.terminal['transaction']
                 and terminal['boot'] == self.terminal['boot'], 'reused switch transaction or generation')
            self.receipts.append(_released(self.generation, generation, terminal, loaded=self.loaded))
            self.step = len(self.order)-1 if self.returning else self.step+1
        self.generation, self.terminal = generation, terminal


def self_check():
    policy = QualificationTransitions()
    def denied(action, *args):
        try:
            action(*args)
        except GuardError:
            return
        raise AssertionError('unbound qualification action was accepted')
    denied(policy.before_prepare, SC, IQ)
    denied(policy.before_prepare, IQ, SC)
    gen = {'invocation': 'old'}
    term = {'passed': True, 'preset': IQ, 'invocation': 'old', 'transaction': 't', 'boot': 'b'}
    policy.prepared(IQ, IQ, gen, term)
    policy.authorize()
    policy.before_prepare(IQ, SC)
    denied(policy.prepared, IQ, SC, gen, dict(term, preset=SC))
    original = {'preset': IQ, 'boot': 'b', 'boot_config': {'enabled': True}, 'router': {'invocation': 'r'}, 'engine': gen}
    # Exercise both switches and prove the return cannot reuse the original IQ3
    # invocation. Fixtures are local files, not a picker or a fake HTTP success.
    from tempfile import TemporaryDirectory
    from coding_cpu_guard import Campaign
    def fixture(path, before, after, source, dest, token):
        target = 'iq3' if dest == IQ else 'sglang'
        identity = dict(owner='owner', observer='observer', policy_sha256='policy', target=target,
                        transaction=token, selection_ns=1, errors=[], passed=True)
        inactive = {'ActiveState': 'inactive', 'ControlGroup': '', 'MainPID': '0'}
        def active(g):
            return dict(ActiveState='active', ControlGroup=g['group'], InvocationID=g['invocation'], MainPID='2')
        old, new = (s+'.service' for s in (source, dest))
        obs = []
        for seq, members in enumerate(({old: active(before), new: inactive}, {old: inactive, new: active(after)}), 1):
            obs.append(dict(boot_id='b', monotonic=float(seq), groups={}, units=members,
                            receipt=dict(identity, seq=seq)))
        path.mkdir()
        (path/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in obs))
        termfile = path/'terminal.json'
        raw = json.dumps(dict(identity, seq=2, monotonic=2.)).encode()
        termfile.write_bytes(raw)
        return dict(term, path=str(termfile), sha256=hashlib.sha256(raw).hexdigest(),
                    transaction=token, preset=dest, invocation=after['invocation'])
    with TemporaryDirectory() as temp:
        root = Path(temp)
        a, b, c = (dict(unit=s+'.service', invocation=inv, group='/'+s) for s, inv in
                   ((IQ,'old'), (SC,'sc4'), (IQ,'returned')))
        policy = QualificationTransitions()
        policy.prepared(IQ, IQ, a, term)
        policy.authorize()
        out = fixture(root/'out', a, b, IQ, SC, 'out')
        policy.prepared(IQ, SC, b, out)
        stale = fixture(root/'stale', b, a, SC, IQ, 'stale')
        denied(policy.prepared, SC, IQ, a, stale)
        back = fixture(root/'back', b, c, SC, IQ, 'back')
        policy.prepared(SC, IQ, c, back)
        denied(policy.before_prepare, IQ, SC)
        assert len(policy.receipts) == 2 and all(r['outgoing_released'] for r in policy.receipts)
        # Failed/active guards may not touch the picker. _prepare's authority
        # checks run before any local status probes, lock acquisition or POST.
        guard = Campaign(root, initial_preset=IQ, allow_switch=True, qualification=True)
        guard.admitted, guard.selected = True, IQ
        guard.transition_policy = policy
        guard.leased = True
        guard._drained = lambda: None
        guard._http = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError('unexpected HTTP'))
        denied(guard._prepare, SC)
        guard.leased = False
        guard._fail(GuardError('lost observation'))
        denied(guard._prepare, IQ)
    binding = {k: v for k, v in original.items() if k != 'preset'} | {'terminal': term}
    require_entry(binding, original, term)
    for key in binding:
        denied(require_entry, dict(binding, **{key: None}), original, term)
    return {'wrong_start_denied': True, 'premature_post_denied': True, 'old_invocation_denied': True,
            'context_bound_before_warm': True}
