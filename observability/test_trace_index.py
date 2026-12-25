import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from uuid import uuid4

from trace_index import drain
from trace_view import build, explorer, snapshot
from traces import agent_id, connect, turn_id, tool_id


class TraceIndexTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.state = self.home / '.local/state/strata-traces'
        self.db = connect(self.state)
        self.addCleanup(self.db.close)
        self.inbox = self.state / 'inbox'
        self.inbox.mkdir(mode=0o700)

    def test_native_hook_redacts_and_keeps_real_tool_latency(self):
        script = '''
        import trace from './strata-traces.js';
        import {homedir} from 'node:os';
        const handlers={};
        trace({on:(e,h)=>handlers[e]=h,getThinkingLevel:()=> 'high'});
        const message={role:'assistant',content:'private-canary',timestamp:Date.now(),model:'qwen4-coder',
          duration:190,ttft:18,stopReason:'toolUse',usage:{input:120,output:12,cacheRead:80,cacheWrite:3}};
        const ctx={sessionManager:{getSessionFile:()=>homedir()+'/.omp/agent/sessions/-dev/root/Sub.jsonl',
          getLeafEntry:()=>({type:'message',parentId:'abc',message:{role:'toolResult'}}),
          getEntry:id=>({type:'message',id,message})}};
        const tool={toolName:'bash',toolCallId:'private-id',args:'private-canary',result:'private-canary'};
        handlers.tool_execution_start(tool,ctx);
        handlers.tool_execution_end({...tool,isError:true},ctx);
        handlers.turn_end({message},ctx);
        '''
        subprocess.run(['node', '--input-type=module', '-e', script], cwd=Path(__file__).parent,
                       env={'HOME': str(self.home), 'PATH': os.environ['PATH']}, check=True, timeout=5)
        root = str(self.home / '.omp/agent/sessions/-dev/root')
        sub = root + '/Sub.jsonl'
        files = [p.read_bytes() for p in self.inbox.iterdir()]
        for data in files:
            self.assertNotIn(b'private-', data)
            self.assertNotIn(b'/-dev/', data)
        self.assertEqual(drain(self.db, self.inbox), (2, 0))
        for data in files:
            (self.inbox / (str(uuid4()) + '.json')).write_bytes(data)
        drain(self.db, self.inbox)
        self.assertEqual(self.db.execute('SELECT id,agent FROM turns').fetchall(), [(turn_id(sub, 'abc'), agent_id(sub))])
        self.assertEqual(self.db.execute('SELECT id,failed FROM tools').fetchall(), [(tool_id(sub, 'private-id'), 1)])
        sessions = snapshot(self.db)
        (summary, agents, tools), = sessions
        self.assertEqual(summary[0], 's' + agent_id(root + '.jsonl')[:12])
        self.assertEqual(summary[2:], [2, 1, 120, 12, 80, 1, 1])
        self.assertEqual(agents[1][1:11], ['qwen4-strata-4x128k', '4×128K', 'high', 1, 12, 120, 80, 3, 18, 190])
        self.assertEqual(agents[1][-1], agents[0][0])
        self.assertEqual(tools[0][1:5], ['bash', 1, 1, 1])
        self.assertGreaterEqual(tools[0][5], 0)
        page = self.state / 'index.html'
        explorer(page, sessions)
        self.assertNotIn('private-', page.read_text() + json.dumps(build(sessions)))

    def test_malformed_stale_and_unfinished_envelopes(self):
        record = {'kind': 'tool', 'id': 'a'*64, 'chain': ['b'*64], 'ts': int(time.time()*1000),
                  'ms': 1.2, 'name': 'private-tool', 'failed': False}
        for row in (record, dict(record, ts=0), dict(record, ms=-1), dict(record, chain=['b'*64]*2)):
            (self.inbox / (str(uuid4()) + '.json')).write_text(json.dumps(row))
        partial = self.inbox / (str(uuid4()) + '.partial')
        partial.write_text('not ready')
        (self.inbox / (str(uuid4()) + '.json')).symlink_to(partial)
        self.assertEqual(drain(self.db, self.inbox), (1, 3))
        self.assertTrue(partial.exists())
        self.assertEqual(self.db.execute('SELECT name FROM tools').fetchall(), [('other',)])
