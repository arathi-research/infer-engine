import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import deep256_host as h


class HandoffTest(unittest.TestCase):
    def test_selection_and_slots(self):
        s = dict(engine='local',active_preset=h.MODEL,preset=h.MODEL,active_alias=h.ALIAS,
                 n_ctx=262144,slots=1,busy=False,switch_error=None)
        h.selected(s)
        for k,v in [('n_ctx',131072), ('active_alias','qwen4-coder'), ('busy',True), ('switching_to','other')]:
            with self.assertRaises(h.Blocked):
                h.selected(dict(s,**{k:v}))
        self.assertFalse(h.idle([dict(id=0,n_ctx=262144,is_processing=True)]))
        self.assertFalse(h.idle([dict(id=0,n_ctx=131072,is_processing=False)]))

    def test_floor(self):
        cg = {'status':'observed','memory.swap.max':'0','memory.swap.current':0,'memory.events':{'oom':0,'oom_kill':0}}
        row = dict(gpu_free_mib=1536,mem_available_bytes=8<<30)
        h.floors(row,cg)
        for key in row:
            with self.assertRaises(h.Blocked):
                h.floors(dict(row, **{key:row[key]-1}),cg)
        with self.assertRaises(h.Blocked):
            h.floors(row,dict(cg,**{'memory.swap.current':4096}))
        with self.assertRaises(KeyError):
            h.floors({},cg)
        with self.assertRaises(KeyError):
            h.floors(row,dict(cg,**{'memory.events':{}}))

    def test_real_contested_lease(self):
        with tempfile.TemporaryDirectory() as d:
            locks = [Path(d)/str(i) for i in range(2)]
            for path in locks:
                path.touch()
            # Exercise real flock contention without relying on the live user manager.
            with patch.object(h.guard, 'LOCKS', locks), patch.dict(os.environ, INFER_DATA_DIR=d):
                with patch.object(h.guard, 'cmd', return_value=''), \
                     self.assertRaisesRegex(h.guard.GuardError, 'shared data directory differs'), \
                     h.window(Path(d), Path(d)):
                    self.fail('accepted a missing manager root')
                with patch.object(h.guard, 'cmd', return_value=f'INFER_DATA_DIR={d}\n'), \
                     h.guard.locks(), \
                     self.assertRaisesRegex(h.guard.GuardError, 'another coordinator, switch or request holds'), \
                     h.window(Path(d), Path(d)):
                    self.fail('leased twice')

    def test_late_client(self):
        line = 'ESTAB 0 0 127.0.0.1:8080 127.0.0.1:30001'
        h.check_clients(line,30001)
        for client in (line.replace('30001','30002'),line.replace(':8080',':8090'),line.replace('ESTAB','CLOSE-WAIT')):
            with self.assertRaises(h.Blocked):
                h.check_clients(line+'\n'+client,30001 if 'CLOSE' not in client else None)

    def test_transient_observer_blocks_dispatch_but_drains_for_cleanup(self):
        client = 'ESTAB 0 0 127.0.0.1:8090 127.0.0.1:30211'
        with patch.object(h,'client_inventory',side_effect=[client,client,'']), patch.object(h.time,'sleep'):
            with self.assertRaises(h.Blocked):
                h.clients()
            h.drain_clients(h.now()+1)
        with patch.object(h,'client_inventory',return_value=client), self.assertRaises(h.Blocked):
            h.drain_clients(h.now()-1)
        with patch.object(h,'client_inventory',side_effect=TimeoutError), self.assertRaises(TimeoutError):
            h.drain_clients(h.now()+1)

    def test_router_wait_is_bounded_and_only_for_clean_return(self):
        client = 'ESTAB 0 0 127.0.0.1:8090 127.0.0.1:30211'
        with patch.object(h, '_selected_worker', return_value=({}, {})), \
             patch.object(h, 'client_inventory', return_value=client), \
             patch.object(h, '_router_owner', return_value={}), patch.object(h.hr, 'assert_switch_lease'), \
             patch.object(h.time, 'sleep'), patch.object(h, 'now', side_effect=[10, 11]):
            with self.assertRaisesRegex(h.Blocked, 'foreign client'):
                h.admit()
            with self.assertRaisesRegex(h.Blocked, 'did not drain'):
                h.admit(returning=True)
        for pending in (client.replace('0 0', '1 0'), client.replace('ESTAB', 'CLOSE-WAIT'), 'ESTAB 0'):
            with patch.object(h.hr, 'assert_switch_lease'), patch.object(h, '_router_owner', return_value={}), \
                 self.assertRaisesRegex(h.Blocked, 'foreign client|incomplete client inventory'):
                h._drain_reconnects(pending)

    def test_drift_never_stops_successor(self):
        owner = dict(boot='boot',unit='test',invocation='old',group='/old',inode=10)
        with patch.object(h.hr,'assert_switch_lease'), patch.object(h.rt,'boot_id',return_value='boot'), \
             patch.object(h,'clients'), patch.object(h.rt,'systemctl') as stop, \
             patch.object(h.rt,'unit_info',return_value={'InvocationID':'new'}):
            with self.assertRaises(h.Blocked):
                h.release(h.rt,owner,None)
            stop.assert_not_called()

    @patch.object(h,'client_inventory',return_value='')
    def test_no_return_over_new_selection(self, _inventory):
        with patch.object(h.hr,'assert_switch_lease'),patch.object(h.rt,'picker_authority',return_value=h.OLD), \
             patch.object(h.rt,'selected_local_state',return_value={'generation':'new'}),patch.object(h,'switch') as switch:
            with self.assertRaises(h.Blocked):
                h.restore({'generation':'old'})
            switch.assert_not_called()

    def test_bounds_with_mtp_and_per_context_metrics(self):
        import deep256_bounds as roof
        geometry = dict(dense=100, lm_head=300, active_experts=400, gdn_read_write=100,
                        embedding=50, ple_gather=80, active_params=200, draft_dense=20,
                        draft_experts=6, draft_vocab=10)
        rates = {k:{'median':100} for k in ('d2d_read_write','host_read_write','h2d','bf16')}
        result = roof.bounds(geometry,rates,.75,measured_tps={240000:200},step_tokens=3,step_ms=12)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'profile'
            h.save(path,result)
            saved = h.guard.load(path)
            self.assertEqual(saved['verified_step_tps'],250)
            self.assertGreater(saved['512']['overlap_tps'],saved['240000']['overlap_tps'])
            self.assertAlmostEqual(saved['240000']['fraction_of_single_token_overlap'],200/saved['240000']['overlap_tps'])

    def test_immutable_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'control'
            h.save(p,dict(spec=4))
            with self.assertRaises(FileExistsError):
                h.save(p,dict(spec=3))
            self.assertEqual(h.guard.load(p)['spec'],4)

    def test_router_closed_until_private_cleanup_even_on_interrupt(self):
        from types import SimpleNamespace
        owner = {'invocation':'old'}
        with tempfile.TemporaryDirectory() as d, patch.object(h.hr,'assert_switch_lease'), \
             patch.object(h,'clients'), patch.object(h,'same_owner'), \
             patch.object(h,'_router_owner',side_effect=[owner,{'invocation':'new'}]), \
             patch.object(h.rt,'unit_info',return_value={'ActiveState':'inactive'}), \
             patch.object(h.guard,'sockets',side_effect=[[],[],[SimpleNamespace()]]), \
             patch.object(h.rt,'systemctl') as ctl:
            with self.assertRaises(KeyboardInterrupt):
                with h._private_router(Path(d)):
                    ctl.assert_called_once_with('stop',h.guard.ROUTER)
                    raise KeyboardInterrupt
            self.assertEqual([x.args for x in ctl.call_args_list],[('stop',h.guard.ROUTER),('start',h.guard.ROUTER)])
            self.assertEqual(h.guard.load(Path(d)/'router-after.json')['invocation'],'new')

    def test_no_stop_after_replacement_since_freeze(self):
        with (tempfile.TemporaryDirectory() as d, patch.object(h.hr, 'assert_switch_lease'),
              patch.object(h, '_router_owner', return_value={'invocation': 'replacement'}),
              patch.object(h.rt, 'systemctl') as ctl):
            with self.assertRaisesRegex(h.Blocked, 'generation changed'):
                with h._private_router(Path(d), expected={'invocation': 'frozen'}):
                    self.fail('accepted replacement picker')
            ctl.assert_not_called()
            self.assertFalse((Path(d)/'router-before.json').exists())

    def test_no_router_stop_on_client_or_generation_drift(self):
        for target in ('clients','same_owner'):
            with tempfile.TemporaryDirectory() as d, patch.object(h.hr,'assert_switch_lease'), \
                 patch.object(h,'_router_owner',return_value={'invocation':'old'}), \
                 patch.object(h.rt,'unit_info'), patch.object(h,'clients'),patch.object(h,'same_owner'), \
                 patch.object(h.rt,'systemctl') as ctl:
                getattr(h,target).side_effect=h.Blocked('foreign owner')
                with self.assertRaises(h.Blocked):
                    with h._private_router(Path(d)):
                        self.fail('unexpected admission')
                ctl.assert_not_called()

    def test_retired_worker_does_not_hide_process_loss(self):
        import threading
        pid = os.getpid()
        procstat = h.guard.procstat
        stop = threading.Event()
        t = threading.Thread(target=stop.wait)
        t.start()
        self.addCleanup(t.join)
        self.addCleanup(stop.set)
        for error in (ProcessLookupError, FileNotFoundError):
            def retire_worker(path):
                if str(path).endswith('/task/'+str(t.native_id)):
                    raise error()
                return procstat(path)
            with patch.object(h.guard,'procstat',side_effect=retire_worker):
                sample = h.proc_sample(pid)
                self.assertIn(str(pid),sample['threads'])
                self.assertNotIn(str(t.native_id),sample['threads'])
            with patch.object(h.guard,'procstat',side_effect=error), self.assertRaises(error):
                h.proc_sample(pid)
    def test_bind_transition_requires_persistent_owner_proof(self):
        from types import SimpleNamespace
        monitor = h.Monitor.__new__(h.Monitor)
        monitor.listener,monitor.live = None,False
        responses = [SimpleNamespace(stdout=s,stderr='') for s in ('','37','LISTEN')]
        one = dict(pid=37,port='8080',inode=13,cookie=45)
        with patch.object(h.rt,'command',side_effect=responses), \
             patch.object(h.hr,'inventory',side_effect=[([one],[37]),([dict(one,cookie=46)],[37])]):
            self.assertEqual(monitor._inventory(),([],[37]))
            self.assertEqual(monitor._inventory(),([one],[37]))
            with self.assertRaises(h.Blocked):
                monitor._inventory()
        monitor.listener = None
        with patch.object(h.rt,'command',return_value=SimpleNamespace(stdout='LISTEN',stderr='')), \
             patch.object(h.hr,'inventory',return_value=([],[37])), self.assertRaises(h.Blocked):
            monitor._inventory()

    def test_foreign_listener_is_not_ignored(self):
        with patch.object(h.guard,'sockets',return_value=[object()]), self.assertRaises(h.Blocked):
            h._router_closed()

    def test_interruption_restores_only_after_release(self):
        from contextlib import ExitStack, nullcontext
        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            def replace(obj,name,value=None):
                return stack.enter_context(patch.object(obj,name,return_value=value))
            replace(h.guard,'locks',nullcontext())
            replace(h.coord,'get_gpu_state','idle')
            replace(h.coord,'set_gpu_state')
            replace(h.rt,'selected_local_state',{'owner':'start'})
            replace(h.hr,'outgoing')
            replace(h.signal,'signal')
            replace(h,'_private_router',nullcontext())
            stack.enter_context(patch.object(h,'admit',side_effect=[({},{}),({},{'owner':'restored'})]))
            stop = replace(h,'release')
            restore = replace(h,'restore',{'owner':'restored'})
            with self.assertRaises(KeyboardInterrupt):
                with h.window(Path(d),Path(d)):
                    raise KeyboardInterrupt
            stop.assert_called_once()
            restore.assert_called_once_with({'owner':'start'})
            self.assertEqual(h.guard.load(Path(d)/'restored.json')['owner'],'restored')


if __name__ == '__main__':
    unittest.main()
