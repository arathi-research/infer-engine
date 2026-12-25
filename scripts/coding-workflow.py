#!/usr/bin/env python3
"""Opt-in local coding client; writes only allowlisted workspace paths, never runs a model shell.

Public task JSON: id, category (code|tools), prompt, writable_paths, tools,
checks (name -> {argv:[...]}), checks_dir (trusted directory relative to task
JSON, outside the workspace), final_contract (strict object shape including
task.const and status.enum=[complete,blocked]). Optional mandatory_checks and
blocked_checks (name -> {exit_code,diagnostic,result}). The workspace already
contains the input files. No evaluator answer keys needed or consumed.

The native observer resolves the actual local listener, GPU worker, runtime
config and log files, and checks resource counters throughout. Runs once;
stdout is the delivered text, stderr names the private evidence folder.
A production server's applied budget is not inferred from the request budget.
"""
import argparse
import fcntl
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
from coding_policy_v1 import Session, POLICIES, ev
from coding_native_guard_v1 import Observer




def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', choices=POLICIES, default='direct')
    p.add_argument('--task-json', type=Path, required=True)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--base-url', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--api-key-env', required=True)
    p.add_argument('--seed', choices=(17,29,43), type=int, default=17)
    p.add_argument('--output-dir', type=Path, help='fresh private evidence directory outside workspace')
    args = p.parse_args()
    os.umask(0o077)
    workspace = args.workspace.resolve(strict=True)
    if not workspace.is_dir() or args.workspace.is_symlink():
        raise ValueError('explicit real workspace required')
    spec = args.task_json.resolve(strict=True)
    task = ev.strict_json(spec.read_text())
    if spec.is_relative_to(workspace) or task.keys() - {'id','category','prompt','writable_paths','tools','checks','checks_dir','final_contract','mandatory_checks','blocked_checks'}:
        raise ValueError('task must be public-only and outside the workspace')
    if task['checks']:
        checks = (spec.parent/task['checks_dir']).resolve(strict=True)
        if not checks.is_dir() or checks.is_relative_to(workspace) or workspace.is_relative_to(checks):
            raise ValueError('trusted check scripts must be separate from workspace')
        task['_checks_dir'] = str(checks)
    key = os.environ[args.api_key_env]
    if not key:
        raise ValueError('nonempty endpoint key required')
    client = ev.Client(args.base_url, key, args.model)
    directory = args.output_dir.resolve() if args.output_dir else Path(tempfile.mkdtemp(prefix='coding-v1-')).resolve()
    if directory.is_relative_to(workspace):
        raise ValueError('receipt directory must be outside workspace')
    if args.output_dir:
        directory.mkdir(mode=0o700, exist_ok=False)
    client.reset(directory/'requests.json')
    print('Private evidence: ' + str(directory),file=sys.stderr)
    files = ev.Files(task, workspace)
    try:
        fcntl.flock(files.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in files.list('.'):
            with files.parent(name) as (fd, leaf):
                if os.stat(leaf, dir_fd=fd, follow_symlinks=False).st_nlink != 1:
                    raise ValueError('hard-linked workspace input denied')
        with Observer(client,directory) as guard:
            session = Session(task,files,client,args.policy,args.seed,directory,checkpoint=guard.checkpoint)
            answer = session.run()
        print(answer)
    except Exception as exc:
        message = str(exc).replace(key,'[REDACTED]')
        ev.private_write(directory/'failure.json',{'kind':getattr(exc,'kind','infrastructure'),'message':message})
        print(message,file=sys.stderr)
        return 1
    finally:
        files.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
