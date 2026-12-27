"""Rebuild one private research artifact with the installed, device-hidden SM86 toolchain."""
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_panel import need

HERE = Path(__file__).resolve().parent
ARCHIVES = '4f4926b3e840098fd7ccb215913a48cec86d1478ee2022d7464cef397a22d884'
GENERATE = '60a811244606d6996cec24b57947801191ad5221b226f8052bfd4434e43e8a4a'
ORIGINAL = '47301dfbd79d5e8eb564fe689c5f3021a0a11945e64147d6216cc6881401809d'
HELP_FORMAT = '2abd2bc0dc3d14ca2d0f98b3e7d718633b0b2cea9319f966c691d030e270b9f8'


class Build:
    def __init__(self, run, track, issue):
        data = Path(os.environ['INFER_DATA_DIR'])
        guard.private(run, data/'qwen4-trial/optimization', issue)
        need(not os.environ.get('CUDA_VISIBLE_DEVICES') and shutil.disk_usage(run).free >= (16 << 30) + (512 << 20),
             'build requires hidden devices and disk reserve')
        self.track = track
        self.stage = stage = run/track
        stage.mkdir(mode=0o700)
        self.inputs = {}
        self.commands = []
        self.install = install = run.parent.parent/'strata'
        self.engine = install/'repo/engine'
        self.sm = sm = install/'build/sm86'
        self.fix = fix = sm.parent/'helpfix'
        self.ninja = sm.parent/'tools/bin/ninja'
        db = sm/'compile_commands.json'
        for name, path in dict(compile_db=db, build_recipe=sm/'build.ninja', ninja=self.ninja,
                               helpfix=fix/'strata', helpfix_object=fix/'generate.o', helpfix_script=fix/'relink.sh',
                               engine_source=self.engine/down.CUDA_SOURCE, engine_archive=sm/'libstrata_kernels.a').items():
            need(self.bind(path) == down.PINS[name], 'installed native input changed: '+name)
        self.records = down._json(db.read_bytes())
        self.nvcc, _ = self.recipe(down.CUDA_SOURCE)
        self.cc, self.obj = self.recipe(down.GENERATE_SOURCE)
        need('--generate-code=arch=compute_86,code=[compute_86,sm_86]' in self.nvcc and
             self.cc[0] == '/usr/bin/g++' and '-ccbin='+self.cc[0] in self.nvcc, 'unexpected SM86 toolchain')
        self.cuda = Path(self.nvcc[0]).parent.parent
        self.runtime = self.cuda/'lib64'
        tools = [down._tool(name) for name in ('taskset', 'nice', 'ionice', 'bwrap')]
        for path in (*tools, Path(self.cc[0]), self.runtime/'libcudadevrt.a', self.runtime/'libcudart.so.12',
                     Path(__file__).resolve(), down.DRIVER, Path('/usr/bin/env')):
            self.bind(path)
        taskset, nice, ionice, bwrap = map(str, tools)
        self.prefix = [taskset, '-c', '16-27', nice, '-n', '19', ionice, '-c', '3', bwrap, '--die-with-parent',
                       '--unshare-net', '--unshare-pid', '--ro-bind', '/', '/', '--dev', '/dev', '--tmpfs', '/sys',
                       '--proc', '/proc', '--bind', str(stage), str(stage)]
        self.env = dict(PATH='/usr/bin:/bin', HOME=str(stage), TMPDIR=str(stage), LC_ALL='C', CCACHE_DISABLE='1',
                        CUDA_VISIBLE_DEVICES='', LD_LIBRARY_PATH=str(self.runtime), PYTHONDONTWRITEBYTECODE='1')
        for program in ('cc1plus', 'as', 'ld', 'collect2'):
            program = self.call([self.cc[0], '-print-prog-name='+program]).decode().strip()
            self.bind(Path('/usr/bin')/program)
        self.link = self.link_recipe('strata', self.obj)
        archives = dict.fromkeys(arg for arg in self.link if arg.endswith('.a') and not arg.startswith('/'))
        listing = ''.join(f'{self.bind(sm/name)}  {name}\n' for name in archives)
        need(hashlib.sha256(listing.encode()).hexdigest() == ARCHIVES, 'changed native archive set')

    def bind(self, path):
        key = str(path)
        if key not in self.inputs:
            self.inputs[key] = down._identity(path)
        return self.inputs[key]['sha256']

    def recipe(self, source):
        return down._compile_record(self.records, self.sm, self.engine/source)

    def call(self, args, *, cwd=None, output=None, timeout=180):
        cwd = cwd or self.sm
        command = [*self.prefix, *map(str, args)]
        self.commands.append(dict(argv=command, cwd=str(cwd), stdout=str(output) if output else None))
        with (self.stage/'build.stderr').open('ab') as log:
            kwargs = dict(env=self.env, cwd=cwd, stdin=subprocess.DEVNULL, check=True, timeout=timeout, stderr=log)
            if output is None:
                return subprocess.run(command, stdout=subprocess.PIPE, **kwargs).stdout
            with output.open('xb') as f:
                subprocess.run(command, stdout=f, **kwargs)

    def link_recipe(self, name, obj):
        raw = self.call([self.ninja, '-C', self.sm, '-t', 'commands', name])
        args = down._link_command(raw, name, self.cc[0])
        need(args.count(obj) == 1, 'unexpected link object')
        for arg in args:
            if arg != obj and arg.endswith(('.o', '.a', '.so')):
                self.bind(self.sm/arg)
        return args

    def compile(self, flags, source, obj, *, timeout=180):
        dep = obj.with_suffix('.d')
        self.call([*flags, '-MD', '-MF', dep, '-o', obj, '-c', source], timeout=timeout)
        target, sep, graph = dep.read_text().replace('\\\n', '').partition(':')
        # NVCC separates its target and colon with a space, unlike the host compiler.
        need(target.rstrip() == str(obj) and sep and graph.strip(), 'invalid native dependencies')
        for name in shlex.split(graph):
            path = self.sm/name
            if not path.is_relative_to(self.stage):
                self.bind(path)
        dep.unlink()

    def relink(self, obj, output):
        link = self.link.copy()
        link[link.index(self.obj)] = str(obj)
        down._output_arg(link, output)
        self.call(link)
        return down._digest(output)

    def reproduce(self, *, compile_generator=False):
        obj = self.fix/'generate.o'
        if compile_generator:
            source = self.fix/'generate.cpp'
            need(self.bind(self.engine/down.GENERATE_SOURCE) == ORIGINAL and
                 self.bind(self.fix/'help-format.patch') == HELP_FORMAT and self.bind(source) == GENERATE,
                 'not the pinned helpfix source')
            obj = self.stage/'baseline.o'
            self.compile(self.cc[:-4], source, obj)
            need(down._digest(obj) == down.PINS['helpfix_object'], 'generator object not reproduced')
        baseline = self.stage/'baseline'
        need(self.relink(obj, baseline) == down.PINS['helpfix'], 'stock link not reproduced')
        baseline.unlink()
        if compile_generator:
            obj.unlink()

    def patch(self, original, overlay, dest):
        program = down._tool('patch')
        for path in (program, original, overlay):
            self.bind(path)
        result = self.call([program, '--batch', '--forward', '--fuzz=0', '-o', dest, original, overlay], cwd=self.stage)
        need(b'offset' not in result and b'fuzz' not in result, 'overlay offset or fuzz')

    def seal(self, outputs, **details):
        (self.stage/'build.stderr').chmod(0o400)
        manifest = dict(protocol=1, track=self.track, engine_sha256=down.PINS['helpfix'], inputs=self.inputs,
                        build_env=self.env, commands=self.commands, installed_cuda_compile=self.nvcc,
                        outputs={str(p): down._identity(p) for p in outputs}, **details)
        return down._seal_build(self.stage, manifest)


def trace(run, issue):
    owner = Build(run, guard.TRACE, issue)
    owner.reproduce(compile_generator=True)
    stage = owner.stage
    source = stage/'generate.cpp'
    owner.patch(owner.fix/'generate.cpp', HERE/'deep256_adaptive_trace.patch', source)
    obj = stage/'generate.o'
    binary = stage/'strata'
    digests = []
    for _ in range(2):
        owner.compile([*owner.cc[:-4], '-iquote', HERE], source, obj)
        digests.append(owner.relink(obj, binary))
        obj.unlink()
    need(digests[0] == digests[1] != down.PINS['helpfix'], 'unchanged or unstable trace build')
    binary.chmod(0o500)
    source.chmod(0o400)
    return owner.seal([source, binary], linked_sha256=digests)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--issue', type=int, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print('Trace executable:', trace(args.run, args.issue)['linked_sha256'][0])
