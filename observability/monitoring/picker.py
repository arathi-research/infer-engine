"""Read the selected local worker without following a switch or starting a model."""
from contextlib import closing
from functools import cache
from http.client import HTTPConnection
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


@cache
def router():
    # Use the deployed picker's selection, lease and connected-socket checks.
    scripts = Path.home() / 'app/infer-server/scripts'
    spec = spec_from_file_location('monitoring_router', scripts / 'context-router.py')
    module = module_from_spec(spec)
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
        from picker_library import QWEN4_STRATA_MODELS
    finally:
        sys.path.pop(0)
    # Sampling must skip a busy handoff rather than waiting behind a model load.
    module.ENGINE_SWITCH_TIMEOUT_S = 0
    return module, QWEN4_STRATA_MODELS


def read_worker(path, key, limit):
    if path not in ('/slots', '/metrics', '/metrics?requests=all'):
        raise ValueError('unsupported monitoring path')
    api, native_models = router()
    mime = 'text/plain' if path == '/metrics' else 'application/json'
    with api.shared_handoff_lease():
        state = api.persisted_selection()
        model = state.get('STRATA_PRESET')
        if state.get('ENGINE') != 'local' or (path != '/slots' and model not in native_models):
            raise ConnectionError('no compatible picker worker')
        generation = api.local_generation(model)
        with closing(HTTPConnection('127.0.0.1', 8080, timeout=2)) as conn:
            conn.auto_open = False
            conn.connect()
            api.require_local_peer(conn.sock, generation[1])
            if api.local_generation(model) != generation:
                raise ConnectionError('worker changed during dispatch')
            conn.request('GET', path, headers={'Authorization': 'Bearer ' + key, 'Accept': mime})
            with conn.getresponse() as response:
                if response.status != 200 or response.headers.get_content_type() != mime:
                    raise ValueError('unsupported worker response')
                body = response.read(limit + 1)
                if len(body) > limit:
                    raise ValueError('oversized worker response')
                return body
