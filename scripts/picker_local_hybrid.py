"""Local picker workers: the qualified Maya and EXL3 recipes, never the SC4 service.

The switch owner supplies a fresh private work directory and enforces the service
cgroup limits. Preflight does not touch the GPU or modify the qualified inputs.
"""
import hashlib
import hmac
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys


BASE = Path(os.environ['INFER_DATA_DIR']) / 'inference-skill-20261117'
HY4 = BASE.parent / 'hy4-bench-v1'
ENGINE = HY4 / 'engine'
WEIGHTS = HY4 / 'weights'
MAYA_CONFIG = Path(os.environ['INFER_MAYA_CONFIG']) if os.environ.get('INFER_MAYA_CONFIG') else None
OCI = BASE / 'runtime/oci-preparation'
LAUNCHER = BASE / 'tools/launch_runtime.py'
AUTH = Path(os.environ['INFER_STRICT_AUTH']) if os.environ.get('INFER_STRICT_AUTH') else None
BWRAP = '/usr/bin/bwrap'
DEVICES = ('/dev/nvidia0', '/dev/nvidiactl', '/dev/nvidia-uvm')
EXL = {
    'qwen36-exl3-3': ('INFER_EXL3_3_ARCHIVE',
                     '6769e49a4dcb24305bd3bce6e209bd17f7a15282f18b21451df5d2e5ad643e7c',
                     'c37ca1a48bdf9199f64c70fa3f26b980e309be0f1fddf942150a76842d9d70f4',
                     'model-download-manifest.json',
                     '13893f0f4da471af910df857cc21838609b0c45ce30b4b40e3881c6a5253ddf7'),
    'qwen36-exl3-4': ('INFER_EXL3_4_ARCHIVE',
                     'd5405d18de03da218ac7f1c8785b483063adb9f12e609f9d64196c8e742f562f',
                     'b55ae896ab079a9a64b2775c5642c672d402fa1e3f49827ee8e9dfcd5f91526a',
                     'qwen36-4bpw-model-download-manifest.json',
                     '64aa7c4fddfdf24019d31431adcbf9e34f0f20695175e864daf0f3730b94f757'),
}


def _pin(path, sha):
    if path is None or not path.is_absolute():
        raise RuntimeError('Required pinned input path is not configured as an absolute path')
    if path.resolve(strict=True) != path or not path.is_file():
        raise RuntimeError(f'Unexpected recipe path: {path}')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise RuntimeError(f'Unexpected recipe generation: {path}')


def _sizes(root, rows):
    for name, size in rows:
        p = root / name
        if p.resolve(strict=True) != p or not p.is_file() or p.stat().st_size != size:
            raise RuntimeError(f'Missing or incomplete model asset: {p}')


def _recipe(model_id):
    if model_id == 'hy4-flash':
        _pin(MAYA_CONFIG, '8a05732b135fa110263693fc1d788612eb6081f747b4750bde095099e163d210')
        receipt = WEIGHTS / 'verified.json'
        _pin(receipt, '40b704f2d93493fbbfe884de5f17186070ffac56a3a09406fe6c971159d04c76')
        _sizes(WEIGHTS, ((r['path'], r['bytes']) for r in json.loads(receipt.read_bytes())['files']))
        _pin(ENGINE / 'build/maya-hy4f', '7f9c59279c56faddc4a7e980ecb59c5b99cf5991c43a9b70ceef2d50dd9509f7')
        _pin(ENGINE / 'source/serve/server.py', '1a3d3bef128813cca725ab0b8ed0da2244bf534719cfb0295a265fa878b06bea')
        config = json.loads(MAYA_CONFIG.read_bytes())
        if (not os.access(ENGINE / 'frontend/bin/python', os.X_OK)
                or not all(Path(p).is_dir() for p in config['lib_dirs'])):
            raise RuntimeError('Missing Maya frontend or CUDA libraries')
        return config

    variable, plan_sha, env_sha, manifest, manifest_sha = EXL[model_id]
    value = os.environ.get(variable)
    if not value or not Path(value).is_absolute():
        raise RuntimeError(f'{variable} must name an absolute archive directory')
    run = Path(value)
    plan = run / 'scratch/artifacts/launch-plan.json'
    env = run / 'candidate-env.json'
    manifest = BASE / 'artifacts' / manifest
    for path, sha in ((plan, plan_sha), (env, env_sha), (manifest, manifest_sha),
                      (LAUNCHER, '60ac236b6efd2a5a8a4237be76aa094a0e816efd50fced051027ffcae8682132'),
                      (LAUNCHER.with_name('prepare_runtime.py'), '9e64f8b3f3672cbe24fffba0c421919cfcc8434f8123b46945e3a938fa3bf986'),
                      (OCI / 'state.json', '3c229ef53fc89184ea52370a36d5d689a9b5e3901938b14104fffe7027a9ccd9'),
                      (AUTH, '6c8b9b321e0aac4ac35f5946e116c10acc6ca2ddf521efc0d67c881136d6e472')):
        _pin(path, sha)
    recipe = json.loads(plan.read_bytes())
    root = Path(recipe['rootfs'])
    _pin(root / 'sgl-workspace/sglang/python/sglang/srt/utils/auth.py',
         '1ecd821d5fefbb196c05f33e6ee1e0cf5731cca03b27e4cce5f563ba20e6b971')
    if shutil.disk_usage(BASE).free < 40 * 1024**3:
        raise RuntimeError('Insufficient private OCI scratch reserve')
    _sizes(Path(recipe['model']), ((r['name'], r['size']) for r in json.loads(manifest.read_bytes())['files']))
    return recipe, env


def _inputs(model_id):
    if model_id != 'hy4-flash' and model_id not in EXL:
        raise ValueError('Unknown hybrid picker model')
    devices = DEVICES + (('/dev/nvidia-uvm-tools',) if model_id == 'hy4-flash' else ())
    if os.geteuid() == 0 or not os.access(BWRAP, os.X_OK):
        raise RuntimeError('Hybrid picker requires an unprivileged bubblewrap service')
    for node in devices:
        if not stat.S_ISCHR(os.lstat(node).st_mode) or not os.access(node, os.R_OK | os.W_OK):
            raise RuntimeError(f'Missing required NVIDIA device: {node}')
    return _recipe(model_id)


def preflight(model_id):
    _inputs(model_id)
    return True


def _write(path, data):
    with path.open('xb') as f:
        f.write(data)


def _maya(config, key, work):
    # Preserve the tested single-card NVMe recipe. Budget another 512 MiB of
    # free VRAM for the picker headroom gate rather than using the bench floor.
    config.update(model_name='hy4-flash', api_key=[key], host='127.0.0.1', port=8080,
                  log='/runtime/engine.log', model_management=False, idle_unload_s=0)
    config['env'].update(HY4F_ROUTE_STATS='/runtime/routing-output.txt', HY4F_VRAM_RESERVE_MB='8562',
                         HY4F_CPU_THREADS=str(min(20, len(os.sched_getaffinity(0)))))
    runtime = work / 'maya'
    runtime.mkdir(mode=0o700)
    cfg = work / 'maya.json'
    _write(cfg, json.dumps(config).encode())
    args = [BWRAP, '--unshare-all', '--share-net', '--die-with-parent', '--new-session',
            '--cap-drop', 'ALL', '--clearenv', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']
    for path in ('/sys', '/usr', '/bin', '/lib', '/lib64', '/etc/ld.so.cache', str(ENGINE),
                 str(WEIGHTS), *config['lib_dirs']):
        args += ['--ro-bind', path, path]
    for node in (*DEVICES, '/dev/nvidia-uvm-tools'):
        args += ['--dev-bind', node, node]
    for name, value in {'HOME': '/tmp', 'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8',
                        'MAYA_UPDATE_CHECK': '0', 'MAYA_SERVER_LOG': '0', 'PYTHONDONTWRITEBYTECODE': '1',
                        'CUDA_VISIBLE_DEVICES': '0', 'LD_LIBRARY_PATH': ':'.join(config['lib_dirs'])}.items():
        args += ['--setenv', name, value]
    return args + ['--bind', str(runtime), '/runtime', '--ro-bind', str(cfg), '/picker/config.json',
                   '--ro-bind', str(Path(__file__).resolve()), '/picker/entry.py', '--chdir', str(ENGINE / 'source'),
                   '--', str(ENGINE / 'frontend/bin/python'), '-B', '/picker/entry.py', 'maya',
                   '--engine', 'maya', '--config', '/picker/config.json', '--host', '127.0.0.1', '--port', '8080']


def _exl(model_id, recipe_env, key, work):
    recipe, env = recipe_env
    args = recipe['command'][3:]  # skip python -m sglang.launch_server
    pos = args.index('--api-key')
    del args[pos:pos + 2]  # the pinned receipt only contains a redaction marker
    args[args.index('--served-model-name') + 1] = model_id
    args[args.index('--port') + 1] = '8080'
    _write(work / 'entry.py', Path(__file__).read_bytes())
    _write(work / 'strict_auth.py', AUTH.read_bytes())
    _write(work / 'credential', key.encode('ascii'))
    launch = ['/usr/bin/python3', '-EsB', str(LAUNCHER), '--model', recipe['model'],
              '--scratch', str(work), '--host-network', '--port', '8080', '--gpu', '--env-file', str(env)]
    for node in DEVICES:
        launch += ['--device', node]
    return launch + ['--', '/opt/sglang/bin/python3', '-B', '/trial/entry.py', 'exl', *args]


def launch(model_id, key, work):
    """Exec the selected worker with no inherited host credentials or secret argv."""
    recipe = _inputs(model_id)
    work = Path(work)
    st = work.lstat()
    if (work.resolve(strict=True) != work or work.parent != BASE / 'picker-local-work'
            or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077):
        raise RuntimeError('Expected a private picker invocation directory on the data volume')
    # Bearer characters are also unescaped in SGLang's serialized config logs.
    if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9._~+/=-]+', key):
        raise ValueError('Invalid picker bearer credential')
    os.umask(0o077)
    argv = _maya(recipe, key, work) if model_id == 'hy4-flash' else _exl(model_id, recipe, key, work)
    os.execve(argv[0], argv, {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})


def _serve_maya():
    # In the Maya namespace. Its UI can otherwise operate on the running
    # engine. Only the model API belongs to a picker-managed worker.
    sys.path.insert(0, str(ENGINE / 'source'))
    from serve import server
    original = server.make_handler

    def make_handler(service):
        # This runs only after StrataEngine received READY from maya-hy4f.
        # The same unit must never silently replace that backend after death.
        if (service.model != 'hy4-flash' or not isinstance(service.api_key, list)
                or len(service.api_key) != 1 or not service.api_key[0] or not service.engine.alive()):
            raise RuntimeError('Maya service identity, authentication or backend unavailable')
        credential = service.api_key[0].encode('ascii')

        def refuse_restart():
            raise server.EngineDied('Picker-managed engine exited; select a preset explicitly')

        service.engine.restart = refuse_restart

        class PickerHandler(original(service)):
            def parse_request(self):
                if not super().parse_request():
                    return False
                path = self.path.partition('?')[0]
                if (self.command, path) == ('GET', '/health'):
                    return True
                auth = self.headers.get_all('Authorization') or []
                parts = auth[0].partition(' ') if len(auth) == 1 else ('', '', '')
                if (self.headers.get('x-api-key') is not None or parts[0].lower() != 'bearer'
                        or not hmac.compare_digest(parts[2].encode(), credential)):
                    self._json(401, {'error': 'Unauthorized'})
                    return False
                if not path.startswith('/v1/') and (self.command, path) != ('GET', '/slots'):
                    self._json(404, {'error': 'Not found'})
                    return False
                return True
        return PickerHandler

    server.make_handler = make_handler
    return server.main()


def _serve_exl():
    # In the read-only OCI image. No exec after expanding the credential;
    # ordinary process listings, the outer launcher and its plan remain clean.
    credential = Path('/trial/credential')
    key = credential.read_bytes()
    credential.unlink()
    name = 'sglang.srt.utils.auth'
    spec = importlib.util.spec_from_file_location(name, '/trial/strict_auth.py')
    auth = importlib.util.module_from_spec(spec)
    sys.modules[name] = auth
    spec.loader.exec_module(auth)
    from sglang import launch_server
    launch_server.load_plugins()
    args = launch_server.prepare_server_args([*sys.argv[1:], '--api-key', key.decode('ascii')])
    try:
        launch_server.run_server(args)
    finally:
        launch_server.kill_process_tree(os.getpid(), include_parent=False)


if __name__ == '__main__':
    variant = sys.argv.pop(1)
    if variant == 'maya':
        sys.exit(_serve_maya())
    if variant != 'exl':
        raise SystemExit('Unknown sandbox worker')
    _serve_exl()
