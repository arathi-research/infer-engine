"""Direct native backends for the local picker; launch replaces the unit's process."""

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import NamedTuple

from picker_library import _QWEN4_256K_FILES, _QWEN4_256K_MTP, _qwen4_256k_default
from picker_library import (GLIMMER_CUDA, GLIMMER_DRAFT, GLIMMER_LLAMA, GLIMMER_MODELS,
                            GLIMMER_SPEC, GLIMMER_TARGET)
from picker_library import (LLAMACPP_MODELS, LOCAL_MODELS, QWEN4_GGUF, QWEN4_MODELS,
                            QWEN4_STRATA_MODELS, STRATA_LOCAL_MODELS, local_available)


_HOME = Path.home()
_DATA = Path(os.environ['INFER_DATA_DIR'])
_STRATA = _HOME / '.local/share/strata'
_BUNDLE = _STRATA / 'terminal/0.1.45.3'
_ENGINE = _STRATA / 'components/engine/0.1.45.3-linux-x86_64-cuda-cuda13'
_PYTHON = _BUNDLE / 'python/bin/python3.12'
_IQ3_PACK = _DATA / 'packs/iq3_s'
_LLAMA = _HOME / 'app/llama.cpp/build/bin'
_CUDA = _HOME / 'app/deps/usr/local/cuda-12.8/lib64'
_Q8 = _DATA / 'models/qwen36-Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf'
_QWEN4_LLAMA = _DATA / 'qwen4-trial/runtime/b12977/ubuntu-cuda-12.8-x64/llama-b12977'
QWEN4_DEFAULT_ARM = 'e4-t13-u256'
QWEN4_256K_DEFAULT_ARM = 'e6-t13-u256-c262144-kvq8'
_QWEN4_DEFAULT_ARMS = {'qwen4-35b-a3b': QWEN4_DEFAULT_ARM,
                       'qwen4-35b-a3b-256k': QWEN4_256K_DEFAULT_ARM}
_QWEN4_ARM = re.compile(
    r'e(?P<cpu_moe>12|8|6|4|3|2)-t(?P<threads>13|8|16)-u(?P<ubatch>128|256|512)'
    r'(?:-b(?P<batch>512|1024|2048))?(?:-tb(?P<batch_threads>16|20))?'
    r'(?P<pin>-p1)?(?:-pl(?P<poll>0|50|100))?'
    r'(?:-d(?P<depth>[123])(?:-dm(?P<draft_moe>cpu|0|1|2|4))?(?:-dp(?P<p_min>00|25|50|75))?)?'
    r'(?:-c(?P<context>131072|262144))?(?:-kv(?P<kv>q8|q8q4|q4))?(?P<two_slots>-np2)?')
_KV_TYPES = {'q8': ('q8_0', 'q8_0'), 'q8q4': ('q8_0', 'q4_0'), 'q4': ('q4_0', 'q4_0')}
_DRAFT_P_MIN = {'00': '0.0', '25': '0.25', '50': '0.50', '75': '0.75'}
_QWEN4_SIDECAR = (_DATA / QWEN4_GGUF).with_name('mtp-Qwen4-35B-A3B-Q4_K_M.gguf')
_QWEN4_SIDECAR_BYTES = 1288913120
_QWEN4_SIDECAR_SHA256 = 'f77f351497d0f9143b8164a20170468715b77265370f75b5bc06e08c78e54330'
_PROFILE = _BUNDLE / 'data/expert-profile.bin'
_MTP = _DATA / 'mtp/rt'
_QWEN4_STRATA_ROOT = _DATA / 'models/Qwen4-35B-A3B-UD-IQ4_XS'
_QWEN4_STRATA_STAGE = _QWEN4_STRATA_ROOT / 'strata-q4_lite'
_QWEN4_STRATA_BUNDLE = _DATA / 'qwen4-trial/strata/repo/terminal'
_QWEN4_STRATA_EXE = _DATA / 'qwen4-trial/strata/build/helpfix/strata'
QWEN4_STRATA_DEFAULT_ARMS = {
    'qwen4-strata': 'mtp1-sp4-mq4all-kvint8-vr2048-pw13-pleram',
    'qwen4-strata-256k': 'mtp1-sp4-kvk8v4-vr2048-pw13-pleram',
    'qwen4-strata-2x128k': 'mtp1-sp4-mq4all-bmtp1-kvk8v4-kvr16384-vr2048-pw13-pleram',
    'qwen4-strata-4x128k': 'mtp1-sp4-mq4all-bmtp1-kvk8v4-kvr16384-vr2304-pw13-pleram',
}
_QWEN4_STRATA_ARM = re.compile(
    r'mtp(?P<mtp>[01])(?:-sp(?P<spec>[234]))?(?:-mq4(?P<mtp_q4>all|proj|head))?'
    r'(?:-bmtp(?P<batch_mtp>[01]))?(?:-ba(?P<batch_fused>[01]))?'
    r'-kv(?P<kv>int8|k8v4|q4_0|fp16)(?:-kvr(?P<kv_resident>16384|32768|65536))?'
    r'-vr(?P<vram_reserve>1536|1792|2048|2200|2304|2560|3072)'
    r'-pw(?P<pool_workers>8|13|16)-ple(?P<ple_io>ram|mmap|direct)')


class Qwen4StrataRecipe(NamedTuple):
    mtp: bool
    spec: str
    mtp_q4: str | None
    batch_mtp: bool
    batch_fused: bool
    kv: str
    kv_resident: str | None
    vram_reserve: str
    pool_workers: str
    ple_io: str


def qwen4_strata_selected_arm(model_id):
    return os.environ.get('QWEN4_STRATA_ARM', QWEN4_STRATA_DEFAULT_ARMS[model_id])


def qwen4_strata_recipe(arm, model_id='qwen4-strata'):
    if model_id not in QWEN4_STRATA_MODELS:
        raise ValueError('unsupported Qwen4 Strata model')
    match = _QWEN4_STRATA_ARM.fullmatch(arm) if isinstance(arm, str) else None
    if not match:
        raise ValueError('unsupported Qwen4 Strata trial arm')
    mtp = match['mtp'] == '1'
    batch_mtp = match['batch_mtp'] == '1'
    batch_fused = match['batch_fused'] == '1'
    if not mtp and (match['spec'] is not None or match['mtp_q4'] is not None or batch_mtp):
        raise ValueError('MTP options require mtp1')
    if (batch_mtp or batch_fused) and LOCAL_MODELS[model_id].get('parallel', 1) < 2:
        raise ValueError('batch options require a multi-slot Qwen4 Strata preset')
    return Qwen4StrataRecipe(mtp, match['spec'] or '4', match['mtp_q4'], batch_mtp, batch_fused,
                             match['kv'], match['kv_resident'], match['vram_reserve'],
                             match['pool_workers'], match['ple_io'])


class Qwen4Recipe(NamedTuple):
    cpu_moe: str
    threads: str
    ubatch: str
    depth: str | None
    batch: str
    batch_threads: str | None
    pin: bool
    poll: str | None
    draft_moe: str | None
    p_min: str | None
    context: int  # Total KV context; each slot gets context // slots.
    kv: str
    slots: int


def qwen4_selected_arm(model_id):
    return os.environ.get('QWEN4_TRIAL_ARM', _QWEN4_DEFAULT_ARMS[model_id])


def qwen4_recipe(arm, model_id='qwen4-35b-a3b'):
    if model_id not in QWEN4_MODELS:
        raise ValueError('unsupported Qwen4 model')
    match = _QWEN4_ARM.fullmatch(arm) if isinstance(arm, str) else None
    if not match:
        raise ValueError('unsupported Qwen4 trial arm')
    slot_ctx = LOCAL_MODELS[model_id]['context']
    context = int(match['context']) if match['context'] else slot_ctx
    slots = 2 if match['two_slots'] else 1
    if context != slots * slot_ctx:
        raise ValueError('Qwen4 trial context per slot must match the model alias')
    return Qwen4Recipe(match['cpu_moe'], match['threads'], match['ubatch'], match['depth'],
                       match['batch'] or '512', match['batch_threads'], bool(match['pin']), match['poll'],
                       match['draft_moe'], _DRAFT_P_MIN.get(match['p_min']), context, match['kv'] or 'q8', slots)


def qwen4_args(arm, model_id='qwen4-35b-a3b'):
    r = qwen4_recipe(arm, model_id)
    k, v = _KV_TYPES[r.kv]
    args = ['-ncmoe', r.cpu_moe, '-t', r.threads, '-ub', r.ubatch, '-b', r.batch,
            '-np', str(r.slots), '-c', str(r.context), '-ctk', k, '-ctv', v,
            '--device', 'CUDA0', '--load-mode', 'mmap', '--lazy-mode', 'on', '--no-repack',
            '--no-mmproj', '--reasoning-format', 'deepseek', '--spec-type', 'draft-mtp' if r.depth else 'none']
    if r.batch_threads is not None:
        args += ['-tb', r.batch_threads]
    if r.pin:
        args += ['-C', '0x5555', '--cpu-strict', '1']
    if r.poll is not None:
        args += ['--poll', r.poll]
    if r.depth:
        args += ['--spec-draft-model', str(_QWEN4_SIDECAR), '--spec-draft-n-max', r.depth]
        if r.draft_moe == 'cpu':
            args.append('--spec-draft-cpu-moe')
        elif r.draft_moe is not None:
            args += ['--spec-draft-ncmoe', r.draft_moe]
        if r.p_min is not None:
            args += ['--spec-draft-p-min', r.p_min]
    return args


def _glimmer_args(model_id):
    recipe = LOCAL_MODELS[model_id]
    slots, window = recipe['parallel'], recipe['context']
    # b13559 takes a total context pool even with a per-slot cap. Reuse
    # prefixes in the slots, without the separate host-side prompt cache.
    args = ['--device', 'CUDA0', '--no-mmproj', '--load-mode', 'dio', '--lazy-mode', 'off',
            '-t', '8', '-tb', '16', '-b', '2048', '-ub', '128', '-ctk', 'q8_0', '-ctv', 'q8_0',
            '-np', str(slots), '-c', str(slots * window), '--no-kv-unified',
            '--kv-unified-per-slot', str(window), '--cont-batching', '--no-context-shift',
            '--cache-ram', '0', '--no-cache-idle-slots', '--cache-prompt',
            '--timeout', '3600', '--log-disable', '--spec-type', GLIMMER_SPEC[model_id]]
    if model_id == GLIMMER_MODELS[0]:
        args += ['--spec-draft-model', GLIMMER_DRAFT, '--spec-draft-n-max', '15',
                 '--spec-draft-device', 'CUDA0', '--spec-draft-ngl', 'all',
                 '--spec-draft-n-ubatch', '128', '--spec-draft-threads', '8',
                 '--spec-draft-threads-batch', '16', '--spec-draft-type-k', 'q8_0',
                 '--spec-draft-type-v', 'q8_0']
    else:
        args += ['--spec-ngram-simple-size-n', '4', '--spec-ngram-simple-size-m', '8']
    return args


def _verify_qwen4_sidecar():
    fd = os.open(_QWEN4_SIDECAR, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or st.st_size != _QWEN4_SIDECAR_BYTES
                or hashlib.file_digest(f, 'sha256').hexdigest() != _QWEN4_SIDECAR_SHA256):
            raise ValueError('incorrect Qwen4 MTP sidecar')


def _qwen4_strata_mtp(model_id, *, verify=False):
    if not _qwen4_256k_default(model_id):
        return _QWEN4_STRATA_STAGE / 'mtp-q4_0'
    if verify:
        for name, (size, digest) in _QWEN4_256K_FILES.items():
            fd = os.open(_QWEN4_256K_MTP / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, 'rb') as f:
                st = os.fstat(fd)
                if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o222
                        or st.st_size != size or hashlib.file_digest(f, 'sha256').hexdigest() != digest):
                    raise ValueError('incorrect Qwen4 256K draft: ' + name)
    return _QWEN4_256K_MTP


def preflight(model_id):
    if model_id not in STRATA_LOCAL_MODELS and model_id not in LLAMACPP_MODELS:
        raise ValueError('unsupported native picker model')
    if not local_available(model_id):
        raise FileNotFoundError(f'{model_id}: incomplete model weights')
    if model_id in GLIMMER_MODELS:
        return  # Catalog admission also checks the entire b13559 loader tree.
    if model_id in LLAMACPP_MODELS:
        if model_id == 'qwen36-q8':
            runtime, weights = _LLAMA, _Q8
            libs = ('libllama.so.0', 'libggml-cuda.so.0')
        else:
            runtime, weights = _QWEN4_LLAMA, _DATA / QWEN4_GGUF
            if qwen4_recipe(qwen4_selected_arm(model_id), model_id).depth:
                _verify_qwen4_sidecar()
            libs = ('libllama.so.1', 'libllama-common.so.1', 'libmtmd.so.1', 'libggml.so.1',
                    'libggml-base.so.1', 'libggml-cuda.so', 'libggml-cpu-x64.so')
        executables = [runtime / 'llama-server']
        files = [weights, runtime / 'libllama-server-impl.so', *(runtime / n for n in libs),
                 *(_CUDA / n for n in ('libcublas.so.12', 'libcudart.so.12', 'libcublasLt.so.12'))]
    elif model_id in QWEN4_STRATA_MODELS:
        r = qwen4_strata_recipe(qwen4_strata_selected_arm(model_id), model_id)
        pack = _QWEN4_STRATA_STAGE / 'pack-trunk40'
        tokenizer = pack / 'tokenizer'
        mtp = _qwen4_strata_mtp(model_id, verify=True)
        executables = [_QWEN4_STRATA_EXE, _PYTHON]
        files = [_QWEN4_STRATA_BUNDLE / 'serve/server.py', _QWEN4_STRATA_BUNDLE / 'tools/strata_tokenizer.py',
                 *(_CUDA / n for n in ('libcublas.so.12', 'libcudart.so.12', 'libcublasLt.so.12')),
                 _QWEN4_STRATA_STAGE / 'trunk40.gguf',
                 _QWEN4_STRATA_ROOT / 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf',
                 pack / 'dense.bin', pack / 'index.txt', pack / 'native_experts.txt',
                 pack / 'expert-profile-40x256.bin',
                 *(tokenizer / n for n in ('chat_template.jinja', 'merges.txt', 'vocab.json', 'tokenizer.json', 'token_type.json'))]
        if r.mtp:
            files += [mtp / n for n in ('dense.bin', 'dense.txt', 'experts.bin', 'draft_vocab.bin')]
    else:
        executables = [_ENGINE / 'strata', _PYTHON]
        tokenizer = _IQ3_PACK / 'tokenizer'
        files = [_BUNDLE / 'serve/server.py', _BUNDLE / 'tools/strata_tokenizer.py',
                 *(_ENGINE / n for n in ('libstrata_kq.so', 'libcublas.so.13', 'libcublasLt.so.13', 'libcudart.so.13')),
                 *(tokenizer / n for n in ('chat_template.jinja', 'merges.txt', 'vocab.json', 'tokenizer.json', 'token_type.json')),
                 _PROFILE, *(_MTP / n for n in ('dense.bin', 'dense.txt', 'experts.bin', 'draft_vocab.bin'))]
    for path in [*files, *executables]:
        if not path.is_file() or not os.access(path, os.R_OK) or not path.stat().st_size:
            raise FileNotFoundError(path)
    for path in executables:
        if not os.access(path, os.X_OK):
            raise PermissionError(path)


def _qwen4_strata_config(model_id, key, work):
    r = qwen4_strata_recipe(qwen4_strata_selected_arm(model_id), model_id)
    pack = _QWEN4_STRATA_STAGE / 'pack-trunk40'
    mtp = _qwen4_strata_mtp(model_id)
    ctx = LOCAL_MODELS[model_id]['context']
    args = ['--pack', str(pack), '--native', str(_QWEN4_STRATA_STAGE / 'trunk40.gguf'),
            '--ple-gguf', str(_QWEN4_STRATA_ROOT / 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf'),
            '--ple-io', r.ple_io, '--expert-profile', str(pack / 'expert-profile-40x256.bin'),
            '--resident-experts', '--kv', r.kv, '--expert-cache', 'auto',
            '--pool-affinity', 'all', '--host-core', 'first',
            '--vram-reserve-mib', r.vram_reserve, '--ram-keep-gib', '8',
            '--max-context', str(ctx), '--pool-workers', r.pool_workers, '--prefill', 'auto']
    if r.kv_resident is not None:
        args += ['--kv-resident', r.kv_resident]
    if r.mtp:
        args += ['--mtp', str(mtp), '--spec', r.spec, '--spec-min-p', '0.5']
        if r.mtp_q4 is not None:
            args += ['--mtp-q4', r.mtp_q4]
        if r.batch_mtp:
            args.append('--batch-mtp')
    else:
        args += ['--spec', '2']
    parallel = int(LOCAL_MODELS[model_id].get('parallel', 1))
    if parallel >= 2:
        args += ['--conversation-cache-slots', '8', '--conversation-cache-mib', '12288',
                 '--conversation-cache-min-free-mib', '8192']
    extra_env = {}
    if r.batch_fused:
        extra_env['STRATA_BATCH_ATTN_ROWS'] = '1'
        extra_env['STRATA_BATCH_GDN_GROUPS'] = '1'
    return dict(exe=str(_QWEN4_STRATA_EXE), cwd=str(_QWEN4_STRATA_BUNDLE), lib_dirs=[str(_CUDA)], args=args,
                arch='qwen4exp', tokenizer=str(pack / 'tokenizer'), model_name=model_id, gpu=0, gpus_asked=True,
                parallel=parallel, host='127.0.0.1', port=8080, fit_max_tokens=False, open_browser=False,
                drafting='mtp' if r.mtp else 'off', mtp=bool(r.mtp), qwen4_efforts=True,
                auto_strata_prefix=(parallel >= 2), extra_env=extra_env,
                reasoning_close_retry=False, reasoning_loop_recovery=False, reasoning_budget_tokens=0,
                answer_room=False, log=str(work / 'engine.log'), api_key=key)


def _strata_config(model_id, key, work):
    if model_id in QWEN4_STRATA_MODELS:
        return _qwen4_strata_config(model_id, key, work)
    pack = _IQ3_PACK
    shards = _DATA / 'models/IQ3_S'
    args = ['--pack', str(pack), '--native', str(shards / 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf'),
            '--ple-gguf', str(shards / 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf'),
            '--expert-profile', str(_PROFILE), '--mtp', str(_MTP), '--resident-experts', '--kv', 'int8',
            '--expert-cache', 'auto', '--spec', '4', '--spec-min-p', '0.5', '--pool-affinity', 'all',
            '--host-core', 'first', '--vram-reserve-mib', '1280']
    args += ['--max-context', '131072', '--pool-workers', '13', '--prefill', 'auto']
    return dict(exe=str(_ENGINE / 'strata'), cwd=str(_BUNDLE), lib_dirs=[str(_ENGINE)], args=args,
                arch='qwen4exp', tokenizer=str(pack / 'tokenizer'), model_name=model_id, gpu=0, gpus_asked=True,
                parallel=1, host='127.0.0.1', port=8080, fit_max_tokens=False, open_browser=False,
                reasoning_close_retry=False, reasoning_loop_recovery=False, reasoning_budget_tokens=0,
                answer_room=False, log=str(work / 'engine.log'), api_key=key)


def launch(model_id, key, work):
    preflight(model_id)
    if not key or key != key.strip() or any(c in key for c in ',\r\n\x00'):
        raise ValueError('expected one nonempty picker credential')
    work = work.resolve(strict=True)
    st = work.stat()
    if not stat.S_ISDIR(st.st_mode) or st.st_mode & 0o077 or st.st_uid != os.getuid():
        raise PermissionError('native picker work directory must be private')
    os.umask(0o077)
    env = {'HOME': str(work), 'PATH': '/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES': '0',
           'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'HF_HUB_OFFLINE': '1'}
    if model_id in LLAMACPP_MODELS:
        cuda, cwd = _CUDA, work
        if model_id in GLIMMER_MODELS:
            if key.startswith('#'):  # b13559 ignores comment lines in --api-key-file.
                raise ValueError('invalid picker credential for llama.cpp')
            runtime, weights, cuda = GLIMMER_LLAMA, GLIMMER_TARGET, GLIMMER_CUDA
            cwd = runtime  # GGML also probes the current directory for backend plugins.
            tuning = _glimmer_args(model_id)
        elif model_id == 'qwen36-q8':
            # The Strata Q8 loader crossed the host rolling-paging limit. The CUDA
            # llama.cpp build keeps CPU experts file-backed instead of copying them.
            runtime, weights = _LLAMA, _Q8
            tuning = ['-c', '131072', '-np', '1', '-ncmoe', '24', '-ctk', 'q8_0', '-ctv', 'q8_0',
                      '-t', '13', '-b', '512', '-ub', '256']
        else:
            runtime, weights = _QWEN4_LLAMA, _DATA / QWEN4_GGUF
            tuning = qwen4_args(qwen4_selected_arm(model_id), model_id)
        with tempfile.NamedTemporaryFile(mode='w', dir=work, delete=False) as private:
            private.write(key + '\n')
        env['LD_LIBRARY_PATH'] = f'{runtime}:{cuda}'
        exe = runtime / 'llama-server'
        args = [exe, '-m', weights, '-a', model_id, '--api-key-file', private.name,
                '--host', '127.0.0.1', '--port', '8080', '--offline', '--no-webui',
                '--slots', '--jinja', '--fit', 'off', '-ngl', 'all', '-fa', 'on', *tuning]
        os.chdir(cwd)
        os.execve(exe, args, env)
    # Only the private config path travels in argv. Leave published presets alone
    # and let systemd, not Strata's orphan scavenger, own the worker lifetime.
    with tempfile.NamedTemporaryFile(mode='w', dir=work, prefix='native-', delete=False) as private:
        cfg = _strata_config(model_id, key, work)
        json.dump(cfg, private)
    bundle = _QWEN4_STRATA_BUNDLE if model_id in QWEN4_STRATA_MODELS else _BUNDLE
    ld_path = str(_CUDA) if model_id in QWEN4_STRATA_MODELS else str(_ENGINE)
    env.update(PYTHONPATH=str(bundle), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               STRATA_NO_PRESET='1', STRATA_START_RETRIES='0', STRATA_KEEP_LEFTOVERS='1',
               LD_LIBRARY_PATH=ld_path)
    args = [_PYTHON, '-B', Path(__file__).resolve(), private.name]
    os.chdir(work)
    os.execve(_PYTHON, args, env)


def _maybe_inject_strata_prefix(req):
    if (not isinstance(req, dict) or 'strata_prefix' in req
            or req.get('cache_prompt') is False or req.get('strata_checkpoint') is False):
        return req
    msgs = req.get('messages')
    if not isinstance(msgs, list) or len(msgs) < 2 or not isinstance(msgs[0], dict):
        return req
    if msgs[0].get('role') != 'system':
        return req
    content = msgs[0].get('content')
    if isinstance(content, str):
        sys_len = len(content)
    elif isinstance(content, list):
        sys_len = sum(len(part.get('text', '')) for part in content
                      if isinstance(part, dict) and part.get('type') == 'text'
                      and isinstance(part.get('text'), str))
    else:
        sys_len = 0
    if sys_len < 1024:
        return req
    return dict(req, strata_prefix={'messages': 1})


def _serve(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    for k, v in (cfg.get('extra_env') or {}).items():
        os.environ[str(k)] = str(v)
    from serve import server
    if cfg.get('qwen4_efforts'):
        from serve import frontend
        # Qwen4's native Jinja template accepts only off (enable_thinking=false), low, high, xhigh.
        # Upstream Strata's default EFFORT maps high->xhigh and passes medium verbatim (template error).
        qwen4_map = {
            'none': None, 'off': None, 'disabled': None, 'false': None,
            'minimal': 'low', 'low': 'low', 'medium': 'high', 'high': 'high',
            'xhigh': 'xhigh', 'max': 'xhigh', 'maximum': 'xhigh',
        }
        frontend._EFFORT_QWEN.clear()
        frontend._EFFORT_QWEN.update(qwen4_map)
        frontend.EFFORT.clear()
        frontend.EFFORT.update(qwen4_map)

    class PickerEngine(server.StrataEngine):
        def restart(self, *args, **kwargs):
            raise server.GpuBusy('Worker stopped; explicitly select its preset again')

        def generate(self, *args, **kwargs):
            # Service.run would resubmit on EngineNonFinite before the first token.
            try:
                yield from super().generate(*args, **kwargs)
            except server.EngineNonFinite as exc:
                raise server.GpuBusy('Native generation failed; request was not replayed') from exc

    make_handler = server.make_handler
    auto_prefix = bool(cfg.get('auto_strata_prefix'))

    def picker_handler(service):
        class Handler(make_handler(service)):
            def _openai(self, req):
                if auto_prefix:
                    req = _maybe_inject_strata_prefix(req)
                return super()._openai(req)

            def _picker_metrics(self):
                if self.path == '/metrics':
                    from serve import prometheus
                    snapshot = service.metrics()
                    snapshot['engine']['model'] = service.model
                    body = prometheus.render(snapshot, service.latencies.snapshot()).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', prometheus.CONTENT_TYPE)
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                with service.status_lock:
                    records = list(reversed(service.history))
                    count = service.totals['requests']
                fields = ('time', 'gen', 'duration_s', 'first_engine_token_s', 'prompt_total',
                          'prompt_read', 'reused', 'output_tokens', 'decode_tok_s',
                          'drafts_offered', 'drafts_accepted')
                rows = []
                for record in records:
                    row = {k: record[k] for k in fields if type(record.get(k)) in (int, float)}
                    row['id'] = hashlib.sha256(record['id'].encode()).hexdigest()
                    finish = record.get('finish')
                    if finish in ('stop', 'length', 'cancelled', 'error', 'tool_calls'):
                        row['finish'] = finish
                    rows.append(row)
                self._json(200, {'requests': rows, 'totals': {'requests': count}},
                           headers={'Cache-Control': 'no-store'})

            def parse_request(self):
                if not super().parse_request():
                    return False
                route = (self.command, self.path)
                if route == ('GET', '/health'):
                    return True
                auth = self.headers.get_all('Authorization', [])
                if (len(auth) != 1 or not auth[0].startswith('Bearer ')
                        or self.headers.get('x-api-key') is not None):
                    self._json(401, {'error': 'Unauthorized'})
                    return False
                if not self._authorized():
                    return False
                # Private Qwen4 monitoring only. No raw JSON, controls or arbitrary queries.
                if (route in (('GET', '/metrics'), ('GET', '/metrics?requests=all'))
                        and service.api_key and cfg.get('model_name') in QWEN4_STRATA_MODELS):
                    self._picker_metrics()
                    return False
                if route not in (('GET', '/v1/models'), ('GET', '/slots'), ('GET', '/props'),
                                 ('POST', '/v1/chat/completions')):
                    self._json(404, {'error': 'Not found'})
                    return False
                return True
        return Handler

    server.StrataEngine = PickerEngine
    server.make_handler = picker_handler
    parallel = str(int(cfg.get('parallel', 1)))
    return server.main(['--engine', 'strata', '--config', config_path, '--host', '127.0.0.1',
                        '--port', '8080', '--parallel', parallel, '--offline'])


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Expected private native server config path')
    raise SystemExit(_serve(sys.argv[1]))
