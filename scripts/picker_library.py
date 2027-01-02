"""Fixed, operator-reviewed picker recipes; request data never specifies a path or executable."""

import json
import os
from pathlib import Path
import re
from stat import S_IMODE, S_ISDIR, S_ISREG


_DATA = Path(os.environ['INFER_DATA_DIR'])
QWEN4_GGUF = (Path('models/Qwen4-35B-A3B') / '139730111990ae9f6dee8c4660d15a3b7a127c95'
              / 'Qwen4-35B-A3B-Q4_K_M.gguf')
QWEN4_MODELS = ('qwen4-35b-a3b', 'qwen4-35b-a3b-256k')
QWEN4_STRATA_MODELS = ('qwen4-strata', 'qwen4-strata-256k', 'qwen4-strata-2x128k', 'qwen4-strata-4x128k')
STRATA_LOCAL_MODELS = ('flash-iq3-s', *QWEN4_STRATA_MODELS)
GLIMMER_MODELS = ('glimmer-30b-dflash-256k', 'glimmer-30b-ngram-2x256k')
LLAMACPP_MODELS = ('qwen36-q8', *QWEN4_MODELS, *GLIMMER_MODELS)

_GLIMMER = _DATA / 'glimmer-trial'
GLIMMER_TARGET = _GLIMMER / 'weights/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
GLIMMER_DRAFT = GLIMMER_TARGET.with_name('dflash-' + GLIMMER_TARGET.name)
GLIMMER_RUNTIME = _GLIMMER / 'runtime/b13559'
GLIMMER_LLAMA = GLIMMER_RUNTIME / 'llama-b13559'
GLIMMER_CUDA = GLIMMER_RUNTIME / 'cuda'
GLIMMER_SPEC = {GLIMMER_MODELS[0]: 'draft-dflash2', GLIMMER_MODELS[1]: 'ngram-simple'}
_GLIMMER_PINS = {
    GLIMMER_TARGET: 'ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91',
    GLIMMER_DRAFT: 'f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2',
    GLIMMER_LLAMA / 'llama-server': '120794d30a818015521ed1f0022858a465a823bb0127427486e673d04fe419b3',
    GLIMMER_LLAMA / 'libggml-cuda.so': '4a7455f7ca9cfa269439b9a5962b06bbf570088ce794915eb2a911303ec533bd',
    GLIMMER_LLAMA / 'libllama-server-impl.so': '864a2af799286d1bec523a8137a4f1d3d31c40e03d2314597ded37439e8358f8',
}
_GLIMMER_SONAMES = {f'lib{name}.so.1': f'lib{name}.so.1.{minor}.0' for name, minor in (
    ('ggml', 3), ('ggml-base', 3), ('llama', 2), ('llama-common', 2), ('mtmd', 2))}
_GLIMMER_LINKS = {**_GLIMMER_SONAMES, **{name[:-2]: name for name in _GLIMMER_SONAMES}}
_GLIMMER_LIBS = {
    GLIMMER_LLAMA: {
        'llama-server', 'libggml-cuda.so', 'libggml-rpc.so', *_GLIMMER_SONAMES.values(),
        *(f'libggml-cpu-{cpu}.so' for cpu in (
            'alderlake', 'cannonlake', 'cascadelake', 'cooperlake', 'haswell', 'icelake', 'ivybridge',
            'piledriver', 'sandybridge', 'sapphirerapids', 'skylakex', 'sse42', 'x64', 'zen4')),
        *(f'libllama-{tool}-impl.so' for tool in (
            'batched-bench', 'bench', 'cli', 'completion', 'fit-params', 'perplexity', 'quantize', 'server')),
    },
    GLIMMER_CUDA: {'libcublas.so.12', 'libcublasLt.so.12', 'libcudart.so.12'},
}


def _glimmer_file(path, files):
    row = files[str(path.relative_to(_GLIMMER))]
    st = path.lstat()
    mode = 0o500 if path.name == 'llama-server' else 0o400
    return (S_ISREG(st.st_mode) and st.st_uid == os.getuid() and S_IMODE(st.st_mode) == mode
            and st.st_size > 0 and re.fullmatch('[0-9a-f]{64}', row['sha256'])
            and row['sha256'] == _GLIMMER_PINS.get(path, row['sha256'])
            and all(type(row[k]) is int and row[k] == value for k, value in (
                ('bytes', st.st_size), ('dev', st.st_dev), ('ino', st.st_ino),
                ('mtime_ns', st.st_mtime_ns), ('ctime_ns', st.st_ctime_ns))))


def _glimmer_present(model_id):
    # The installer hashes the real files once. Bind that receipt to the exact
    # installed inodes and both loader search directories without paging weights in.
    try:
        if _GLIMMER.resolve(strict=True) != _GLIMMER or re.search(r'[:;$]', str(_GLIMMER)):
            return False
        for directory in (_GLIMMER, GLIMMER_TARGET.parent, GLIMMER_RUNTIME.parent, GLIMMER_RUNTIME, *_GLIMMER_LIBS):
            st = directory.lstat()
            if (not S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022
                    or (directory in (GLIMMER_RUNTIME, *_GLIMMER_LIBS) and S_IMODE(st.st_mode) != 0o500)):
                return False
        receipt = GLIMMER_RUNTIME / 'verified.json'
        st = receipt.lstat()
        if (not S_ISREG(st.st_mode) or st.st_uid != os.getuid() or S_IMODE(st.st_mode) != 0o400
                or st.st_size > 65536):
            return False
        data = json.loads(receipt.read_bytes())
        if data['version'] != 'b13559' or data['verified'] is not True:
            return False
        files = data['files']
        if not _glimmer_file(GLIMMER_TARGET, files) or (
                model_id == GLIMMER_MODELS[0] and not _glimmer_file(GLIMMER_DRAFT, files)):
            return False
        for directory, names in _GLIMMER_LIBS.items():
            links = _GLIMMER_LINKS if directory == GLIMMER_LLAMA else {}
            if (set(os.listdir(directory)) != names.union(links)
                    or any(os.readlink(directory / name) != dest for name, dest in links.items())
                    or not all(_glimmer_file(directory / name, files) for name in names)):
                return False
        return os.access(GLIMMER_LLAMA / 'llama-server', os.X_OK)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        return False


def _present(path, size=None):
    try:
        st = path.stat()
    except OSError:
        return False
    return S_ISREG(st.st_mode) and (st.st_size == size if size is not None else st.st_size > 0)


def _hy4_present():
    # Consult the acquisition receipt, not the contents of the 115 GB bundle.
    root = _DATA / 'hy4-bench-v1/weights'
    try:
        with (root / 'verified.json').open('rb') as f:
            receipt = json.loads(f.read(16385))
        if (receipt['verified'] is not True
                or receipt['repository'] != 'alesha-pro/Hy4-flash-Uncensored-GGUF'
                or receipt['revision'] != '239e9f9b7edf36c96eebe3d17ccdb83302bf228d'):
            return False
        files = {row['path']: row for row in receipt['files']}
        for i, size in enumerate((51095386112, 63360616128), 1):
            shard = f'Hy4-flash-IQ2_XXS-{i:05}-of-00002.gguf'
            row = files[shard]
            if (row['bytes'] != size or row['digest_type'] != 'sha256'
                    or not isinstance(row['publisher_digest'], str) or len(row['publisher_digest']) != 64
                    or row['verified_sha256'] != row['publisher_digest'] or not _present(root / shard, size)):
                return False
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def _recipe(model_id, label, hint, context, parallel=1):
    return dict(id=model_id, label=label, hint=hint, context=context, parallel=parallel, engine='local')


LOCAL_MODELS = {r['id']: r for r in (
    _recipe('hy4-flash', 'Hy4 Flash · IQ2_XXS', 'Project Maya · CPU/GPU experts · NVMe lookup table · 256K', 262144),
    _recipe('flash-iq3-s', 'Flash-Next · IQ3_S', 'Strata · higher-precision experts · 128K', 131072),
    _recipe('qwen36-q8', 'Qwen3.6 35B-A3B · Q8_0', 'Native GGUF · CPU/GPU offload · 128K', 131072),
    _recipe('qwen4-35b-a3b', 'Qwen4 35B-A3B · Q4_K_M', 'Native GGUF · CPU/GPU offload · text · 128K', 131072),
    _recipe('qwen4-35b-a3b-256k', 'Qwen4 35B-A3B · Q4_K_M · 256K', 'Native GGUF · CPU/GPU offload · text · 256K', 262144),
    _recipe(GLIMMER_MODELS[0], 'Glimmer Solo', 'Muse Glimmer 1.5 30B Q4_K · 1×256K DFlash-2 · text', 262144),
    _recipe(GLIMMER_MODELS[1], 'Glimmer Duo', 'Muse Glimmer 1.5 30B Q4_K · 2×256K n-gram 4/8 · text', 262144, parallel=2),
    _recipe('qwen4-strata', 'Qwen4 35B-A3B · Strata UD-IQ4_XS', 'Strata · Q4_Lite + MTP · text · 128K', 131072),
    _recipe('qwen4-strata-256k', 'Qwen4 35B-A3B · Strata UD-IQ4_XS · 256K', 'Strata UD-IQ4_XS + MTP Q4_0 (Dec 7) · spec 4 · 256K', 262144),
    _recipe('qwen4-strata-2x128k', 'Qwen4 35B-A3B · Strata 2×128K', 'Strata · UD-IQ4_XS + MTP · 2 concurrent 128K slots', 131072, parallel=2),
    _recipe('qwen4-strata-4x128k', 'Qwen4 35B-A3B · Strata 4×128K', 'Strata · UD-IQ4_XS + MTP · 4 concurrent 128K slots', 131072, parallel=4),
    *(_recipe(f'qwen36-exl3-{b}', f'Qwen3.6 35B-A3B · {b} bpw', 'SGLang · EXL3 · 128K', 131072) for b in (3, 4)),
)}


_QWEN4_256K_MTP = Path(os.environ['INFER_DATA_DIR']) / 'qwen4-trial/strata/deep256/1830236f2be49b55a724ed5be701be0544ade9c5879c1c4e3e2c447e19c9db76'
_QWEN4_256K_FILES = {'dense.bin': (67713024, 'dc833cac1baf39ea08dcdb3a13df524d4cd09067e1fdabcd4dfd85e194d433c0'), 'dense.txt': (1622, '5eaf269419624d26dbb437fc3bacea8a8503855f86f2ded45f9c71f61b3d91e7'), 'draft_vocab.bin': (162100, '369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25'), 'experts.bin': (452984832, '1a9f773d6e1f0951ccf2e5c8e8de9c8d7abe2102cb7c1c048955577857438dba'), 'experts.txt': (86, '670d057f2ad18c5d4b3c88af3bfe3e1afadb0f7c505e37a032d6cbe706ab6f49')}


def _qwen4_256k_default(model_id):
    return model_id == 'qwen4-strata-256k' and 'QWEN4_STRATA_ARM' not in os.environ


def _qwen4_256k_present():
    mtp = _QWEN4_256K_MTP
    try:
        if (mtp.resolve(strict=True) != mtp or mtp.stat().st_uid != os.getuid()
                or {p.name for p in mtp.iterdir()} != set(_QWEN4_256K_FILES)):
            return False
        for name, (size, _) in _QWEN4_256K_FILES.items():
            st = (mtp / name).lstat()
            if (not S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o222
                    or st.st_size != size):
                return False
    except OSError:
        return False
    return _qwen4_strata_present(mtp)


def _qwen4_strata_present(mtp=None):
    root = _DATA / 'models/Qwen4-35B-A3B-UD-IQ4_XS'
    try:
        with (root / 'verified.json').open('rb') as f:
            receipt = json.loads(f.read(16385))
        if (receipt['verified'] is not True
                or receipt['repository'] != 'unsloth/Qwen4-35B-A3B-GGUF'
                or receipt['revision'] != '85a51187d937d87d799be9a10fa30732ee31432c'):
            return False
        files = {row['path']: row for row in receipt['files']}
        expected = (
            ('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf', 20516282464),
            ('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf', 11520258240),
        )
        if mtp is None:
            expected += (('MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf', 2006805984),)
        for rel, size in expected:
            row = files[rel]
            if (row['bytes'] != size or not isinstance(row['publisher_sha256'], str)
                    or len(row['publisher_sha256']) != 64
                    or row['verified_sha256'] != row['publisher_sha256']
                    or not _present(root / rel, size)):
                return False
    except (OSError, KeyError, TypeError, ValueError):
        return False
    staged = root / 'strata-q4_lite'
    pack = staged / 'pack-trunk40'
    if mtp is None:
        mtp = staged / 'mtp-q4_0'
    return all(_present(p) for p in (
        staged / 'trunk40.gguf',
        pack / 'dense.bin', pack / 'index.txt', pack / 'native_experts.txt',
        pack / 'expert-profile-40x256.bin', pack / 'tokenizer/tokenizer.json',
        mtp / 'dense.bin', mtp / 'dense.txt', mtp / 'experts.bin', mtp / 'draft_vocab.bin',
    ))


def local_available(model_id):
    if model_id in GLIMMER_MODELS:
        return _glimmer_present(model_id)
    if model_id == 'hy4-flash':
        return _hy4_present()
    # Strata's IQ3_S release needs both native GGUF shards and the unpacked pack.
    # Q2_0, IQ3_XXS and Coder IQ1_M already have real production picker rows.
    iq3 = _DATA / 'models/IQ3_S'
    pack = _DATA / 'packs/iq3_s'
    if model_id == 'flash-iq3-s':
        return all(_present(path, size) for path, size in (
        (iq3 / 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf', 54817524224),
        (iq3 / 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf', 28800138432),
        (pack / 'experts.bin', 50292326400), (pack / 'dense.bin', 1538035200),
        (pack / 'index.txt', 93685), (pack / 'native_experts.txt', 3304),
        (pack / 'tokenizer/tokenizer.json', 541),
        ))

    # Q8 is a native GGUF release, NOT an experts.bin/dense.bin pack.
    if model_id == 'qwen36-q8':
        return _present(_DATA / 'models/qwen36-Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf', 37801097504)
    if model_id in QWEN4_MODELS:
        return _present(_DATA / QWEN4_GGUF, 36007915136)
    if _qwen4_256k_default(model_id):
        return _qwen4_256k_present()
    if model_id in QWEN4_STRATA_MODELS:
        return _qwen4_strata_present()

    # Exclude the separately selectable stock SC4 model. Do not parse the
    # multi-megabyte tensor indices or mistake calibration tensors for weights.
    for bpw, sizes in (('3.00', (8271745001, 7572593812)), ('4.00', (8408496323, 8258297614, 3443272156))):
        if model_id != 'qwen36-exl3-' + bpw[0]:
            continue
        root = _DATA / 'inference-skill-20261117/models' / f'Qwen3.6-35B-A3B-EXL3-{bpw}bpw-H5'
        return all(_present(root / f'model-{i:05}-of-{len(sizes):05}.safetensors', size)
                   for i, size in enumerate(sizes, 1)) and all(_present(root / name) for name in (
                       'config.json', 'quantization_config.json', 'model.safetensors.index.json', 'tokenizer.json'))

    return False
