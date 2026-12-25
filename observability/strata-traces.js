// OMP extension: emit only opaque identities, durations and numeric usage.
// Never forward the event, message content, tool arguments, results or errors.
import { createHash, randomUUID } from 'node:crypto';
import { writeFile, rename, unlink } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

const sessions = join(homedir(), '.omp/agent/sessions') + '/';
const inbox = join(homedir(), '.local/state/strata-traces/inbox');
const efforts = new Set(['off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']);
const tools = new Set(('read write edit bash grep glob find task wait todo ask eval web_search web_fetch ' +
  'lsp ast_edit ast_grep debug browser archive python todo_write submit_result yield').split(' '));
const modelPattern = /^(?:gpt-\d(?:\.\d)?-(?:astra|sol|terra|luna)|qwen4-(?:coder|duo|256k|solo|fallback(?:-256k)?|strata(?:-256k|-2x128k|-4x128k)?|35b-a3b(?:-256k)?)|qwen3\.8-flash-next-(?:coder-iq1_m|q2_0|iq3_xxs)|Qwen3-30B-A3B|Qwen4-35B-A3B)$/;
const digest = (...parts) => createHash('sha256').update(parts.join('\0')).digest('hex');

function identity(file) {
  if (!file?.startsWith(sessions) || !file.endsWith('.jsonl')) return;
  const parts = file.slice(sessions.length, -6).split('/');
  if (parts.length < 2 || parts.length > 34) return;
  const dir = sessions + parts.shift() + '/';
  return parts.map((_, i) => digest('agent', dir + parts.slice(0, i + 1).join('/') + '.jsonl'));
}

// A rename makes each envelope indivisible even if a collector starts mid-write.
// One-way local delivery: a full disk or disabled collector cannot abort a tool.
async function send(row) {
  const path = join(inbox, randomUUID());
  try {
    await writeFile(path + '.partial', JSON.stringify(row), { mode: 0o600, flag: 'wx' });
    await rename(path + '.partial', path + '.json');
  } catch (error) {
    if (error.code !== 'ENOENT') await unlink(path + '.partial').catch(() => {});
  }
}

export default function strataTraces(pi) {
  const starts = new Map();
  pi.on('tool_execution_start', event => {
    starts.set(event.toolCallId, { ts: Date.now(), clock: performance.now() });
  });
  pi.on('tool_execution_end', (event, ctx) => {
    const start = starts.get(event.toolCallId);
    starts.delete(event.toolCallId);
    const file = ctx.sessionManager.getSessionFile();
    const chain = identity(file);
    if (!start || !chain) return;
    void send({ kind: 'tool', chain, id: digest('tool', file, event.toolCallId),
      ts: start.ts, ms: performance.now() - start.clock, failed: event.isError,
      name: tools.has(event.toolName) ? event.toolName : 'other' });
  });
  pi.on('turn_end', ({ message }, ctx) => {
    const manager = ctx.sessionManager;
    const file = manager.getSessionFile();
    const chain = identity(file);
    if (!chain || message?.role !== 'assistant') return;
    // The assistant entry precedes any tool results. Use the actual persisted ID
    // so an eventual OMP statistics refresh cannot count the same turn twice.
    let entry = manager.getLeafEntry();
    while (entry && !(entry.type === 'message' && entry.message.role === 'assistant')) {
      entry = entry.parentId && manager.getEntry(entry.parentId);
    }
    if (!entry || entry.message.timestamp !== message.timestamp) return;
    const u = message.usage;
    const effort = pi.getThinkingLevel();
    void send({ kind: 'turn', chain, id: digest('turn', file, entry.id), ts: message.timestamp,
      model: modelPattern.test(message.model) ? message.model : 'other',
      effort: efforts.has(effort) ? effort : null, ms: message.duration, ttft: message.ttft,
      input: u?.input, output: u?.output, cache_read: u?.cacheRead, cache_write: u?.cacheWrite,
      failed: ['error', 'aborted'].includes(message.stopReason) });
  });
}
