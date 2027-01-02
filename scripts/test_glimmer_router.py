"""Exercise the picker's local routes without a listener, credentials or a worker."""
from contextlib import ExitStack, nullcontext
from http.client import HTTPConnection, HTTPResponse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch


SOLO = 'glimmer-30b-dflash-256k'
DUO = 'glimmer-30b-ngram-2x256k'


class GlimmerRouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = tempfile.TemporaryDirectory()
        cls.addClassCleanup(root.cleanup)
        scripts = Path(__file__).resolve().parent
        spec = spec_from_file_location('glimmer_router', scripts / 'context-router.py')
        cls.router = module_from_spec(spec)
        with patch.dict(sys.modules), patch.object(sys, 'path', [str(scripts), *sys.path]), patch.dict(
                os.environ, INFER_DATA_DIR=root.name, MODELS_DIR=root.name,
                ENV_FILE=root.name + '/env', SGLANG_CONFIG=root.name + '/sglang.json'):
            sys.modules.pop('picker_library', None)
            spec.loader.exec_module(cls.router)

    def post(self, path, payload):
        # Exercise the real HTTP parser, model dispatch and response relay after auth.
        body = json.dumps(payload).encode()
        client, server = socket.socketpair()
        with client, server, patch.object(self.router.Handler, '_authenticate', return_value=True):
            client.settimeout(2)
            server.settimeout(2)
            client.sendall(f'POST {path} HTTP/1.0\r\nAuthorization:\r\nContent-Length: {len(body)}\r\n\r\n'.encode() + body)
            self.router.Handler(server, ('127.0.0.1', 0), None)
            server.close()
            with HTTPResponse(client) as response:
                response.begin()
                return response.status, response.read()

    def test_only_available_variant_is_listed_and_selectable_by_alias(self):
        r = self.router
        owner = {}

        def switch(engine, preset, *, request):
            owner.update(engine=engine, strata_preset=preset)

        for selected, alias, missing, slots in ((DUO, 'glimmer-duo', 'glimmer-solo', 2),
                                                (SOLO, 'glimmer-solo', 'glimmer-duo', 1)):
            with self.subTest(alias=alias), patch.multiple(
                    r, local_available=lambda mid: mid == selected,
                    parse_engine_status=owner.copy, run_switch_engine=switch,
                    family_context_options=dict, persisted_selection=dict, gpu_vram_snapshot=lambda: None):
                models = {row['id']: row for row in json.loads(r.models_payload())['data'] if row['owned_by'] == 'local'}
                self.assertEqual(set(models), {selected, alias})
                self.assertEqual(models[alias]['canonical_id'], selected)
                self.assertEqual(models[selected]['alias'], alias)
                for row in models.values():
                    self.assertEqual((row['parallel'], row['max_model_len']), (slots, 262144))
                for path in ('/switch-preset', '/switch-engine'):
                    owner.clear()
                    code, _ = self.post(path, dict(engine='local', preset=missing, sync=True))
                    self.assertEqual(code, 503)
                    self.assertFalse(owner)
                    code, body = self.post(path, dict(engine='local', preset=alias, sync=True))
                    self.assertEqual(code, 200)
                    status = json.loads(body)
                    self.assertEqual((status['active_preset'], status['active_alias'], status['slots'], status['n_ctx']),
                                     (selected, alias, slots, 262144))
                    cards = {row['alias']: row['available'] for row in status['presets'] if row['group'] == 'glimmer'}
                    self.assertEqual(cards, {alias: True, missing: False})

    def test_duo_stream_uses_canonical_model_and_per_slot_not_total_context(self):
        r = self.router
        for context in (262144, 524288):
            with self.subTest(context=context), ExitStack() as stack:
                metadata, meta_peer = socket.socketpair()
                chat, chat_peer = socket.socketpair()
                for sock in (metadata, meta_peer, chat, chat_peer):
                    stack.enter_context(sock)
                    sock.settimeout(2)
                sockets = iter((metadata, chat))
                stack.enter_context(patch.object(HTTPConnection, 'connect', lambda conn: setattr(conn, 'sock', next(sockets))))
                stack.enter_context(patch.multiple(
                    r, shared_handoff_lease=nullcontext, require_local_peer=lambda sock, pid: None,
                    persisted_selection=lambda: dict(ENGINE='local', STRATA_PRESET=DUO, LOCAL_INVOCATION='a' * 32),
                    running_generation=lambda unit: ('a' * 32, '1')))
                model = dict(id=DUO, owned_by='llamacpp', meta=dict(n_ctx=context))
                info = json.dumps(dict(data=[model])).encode()
                meta_peer.sendall(f'HTTP/1.0 200 OK\r\nContent-Length: {len(info)}\r\n\r\n'.encode() + info)
                stream = b'data: {"choices":[]}\n\ndata: [DONE]\n\n'
                chat_peer.sendall(f'HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {len(stream)}\r\n\r\n'.encode() + stream)
                payload = dict(model='glimmer-duo', stream=True, messages=[dict(role='user', content='Hi')])
                code, body = self.post('/v1/chat/completions', payload)
                if context == 524288:
                    self.assertEqual(code, 503)
                    continue
                self.assertEqual((code, body), (200, stream))
                self.assertGreater(chat.gettimeout(), 607)  # Measured cold wave exceeded the old 600s limit.
                with chat_peer.makefile('rb') as request:
                    self.assertEqual(json.loads(request.read().split(b'\r\n\r\n', 1)[1]), dict(payload, model=DUO))


if __name__ == '__main__':
    unittest.main()
