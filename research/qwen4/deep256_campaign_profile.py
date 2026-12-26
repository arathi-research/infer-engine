"""Closed private-runtime identities. The public picker and its alias remain solo."""
from enum import Enum
from pathlib import Path


class Profile(Enum):
    SOLO = ('qwen4-strata-256k', 1, 262144)
    DUO = ('qwen4-strata-2x128k', 2, 131072)
    QUAD = ('qwen4-strata-4x128k', 4, 131072)

    @property
    def model(self):
        return self.value[0]

    @property
    def width(self):
        return self.value[1]

    @property
    def context(self):
        return self.value[2]

    def slots(self, rows):
        if (not isinstance(rows, list) or len(rows) != self.width or
                not all(isinstance(row, dict) and type(row.get('id')) is int and
                        type(row.get('n_ctx')) is int and row['n_ctx'] == self.context and
                        type(row.get('is_processing')) is bool for row in rows) or
                {row['id'] for row in rows} != set(range(self.width))):
            raise RuntimeError('wrong active slot topology')
        return sorted(row['id'] for row in rows if row['is_processing'])

    def argv(self, cfg):
        # Closed transformation of the pinned serve.server.engine_args: no
        # implicit draft fallback, fitting, learned profile or extra switches.
        if (cfg['model_name'] != self.model or type(cfg['parallel']) is not int or cfg['parallel'] != self.width
                or cfg['auto_strata_prefix'] is not (self.width > 1) or not cfg['mtp'] or cfg['drafting'] != 'mtp'
                or cfg['host'] != '127.0.0.1' or cfg['port'] != 8080):
            raise RuntimeError('wrong private worker profile')
        args = cfg['args']
        expected = {'--kv': 'k8v4', '--spec': '4', '--spec-min-p': '0.5', '--max-context': str(self.context),
                    '--vram-reserve-mib': '2304' if self.width == 4 else '2048', '--pool-workers': '13'}
        if self.width > 1:
            expected.update({'--kv-resident': '16384', '--mtp-q4': 'all', '--conversation-cache-slots': '8',
                             '--conversation-cache-mib': '12288', '--conversation-cache-min-free-mib': '8192'})
        if (any(args.count(k) != 1 or args[args.index(k)+1] != v for k, v in expected.items()) or
                args.count('--batch-mtp') != int(self.width > 1) or args.count('--mtp') != 1 or
                '--batch' in args or (self.width > 1 and cfg['extra_env'])):
            raise RuntimeError('unapproved recipe')
        cmd = [cfg['exe'], '--serve', *args]
        if self.width == 1:
            return [*cmd, '--conversation-cache-mib', '11264']
        cmd += ['--batch', str(self.width)]
        with Path(cfg['exe']).open('rb') as binary:
            import mmap
            with mmap.mmap(binary.fileno(), 0, access=mmap.ACCESS_READ) as image:
                if image.find(b'--conversation-cache-min-tokens') != -1:
                    cmd += ['--conversation-cache-min-tokens', '1024']
        return cmd
