"""Offline regression checks for fixed-preset benchmark authority."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import coding_cpu_guard as guard


def fixed_self_check():
    iq, sc = guard.IQ, guard.SC
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/'.engine-state').write_text('ENGINE=strata\nSTRATA_PRESET=fixed\n')
        boot = root/'boot'
        boot.write_text('boot')
        def admitted():
            g = guard.Campaign(root, initial_preset=iq, allow_switch=False)
            g.router, g.engine = {'invocation':'router'}, {'invocation':'entry'}
            g.terminal = {'sha256':'entry-receipt'}
            g.entry_terminal = dict(g.terminal)
            g.original = dict(boot='boot', boot_config={}, preset=iq, engine=dict(g.engine))
            g.selected, g.key, g.admitted = iq, 'fixture', True
            g._drained = lambda: None
            g._router_listener = lambda: g.router
            return g

        g = admitted()
        for operation in (lambda: g._prepare(sc), lambda: g.begin_batch('A'),
                          lambda: g._http(8090, '/switch-preset', {'preset':sc})):
            try:
                operation()
            except guard.GuardError:
                pass
            else:
                raise AssertionError('fixed-preset scope violation accepted')

        current = {iq:{'ControlGroup':'/app/iq'}, sc:{'ControlGroup':'/app/sc'}}
        assert g._gpu_owners_allowed(current, ['/app/iq/worker'], iq, None)
        for wrong in ('/app/sc', '/app/iq-other', '/other'):
            assert not g._gpu_owners_allowed(current, ['/app/iq', wrong], iq, None)
        assert g._samples_slots('C') and g._samples_slots('D')
        assert not guard.Campaign(root)._samples_slots('C')

        # Final idle count mismatches remain measurable failures, not a missing
        # receipt or a guessed number based on the granted windows.
        g.leased = True
        g.batch = dict(arm='C', start_ns=1, open={}, base_count=71, last_native_total=71,
                       windows=[dict(pid=8,open_ns=2,close_ns=3)], max_processing_slots=1,
                       slot_samples=2, slot_proof=None, logs=[])
        g._sample_batch = lambda fast: None
        g._idle = lambda _: None
        g._stable = lambda _: (g.engine, {})
        g.terminals = {}
        g._terminal_inventory = lambda: {}
        g._native_count = lambda: 73
        result = g.end_batch()
        assert not result['valid'] and 'differs' in result['error']
        assert result['native_counter'] == dict(baseline=71,last_total=73,delta=2,grants=1)

        for drift in ('selection', 'cached_generation', 'live_generation', 'receipt'):
            g = admitted()
            requests = []
            def http(port, path, body=None, **options):
                requests.append((port,path,body))
                if port != 8090 or path != '/status' or body is not None:
                    raise AssertionError('unsafe cleanup request')
                return dict(preset=sc if drift=='selection' else iq, busy=False, switch_error=None)
            g._http = http
            if drift=='cached_generation':
                g.engine = {'invocation':'replacement'}
            if drift=='receipt':
                g.terminal = {'sha256':'replacement-receipt'}
            g._stable = lambda _: ({'invocation':'replacement'}, {})
            with patch.object(guard,'APP',root), patch.object(guard,'BOOT',boot), \
                 patch.object(guard,'units',return_value={iq+'.service':{}}), \
                 patch.object(guard,'binding',return_value={'invocation':'replacement'}), \
                 patch.object(guard,'boot_config',return_value={}), patch.object(guard,'locks',return_value=nullcontext()):
                result = g.finish()
            assert result['restored'] is False and result['actual_preset'] == (sc if drift=='selection' else iq)
            assert requests and all(r == (8090,'/status',None) for r in requests)
            assert result.get('locks_free') and result.get('boot_unchanged') and result.get('owned_work_drained')
            assert 'verified_answer' not in result
