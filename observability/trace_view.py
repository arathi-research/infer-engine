"""Render only numeric aggregates and vetted labels from the private trace index."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

from research_dashboard import _target

AGENTS = ['Agent', 'Model', 'Preset', 'Effort', 'Turns', 'Output', 'Input', 'Cache read', 'Cache write',
          'Mean TTFT ms', 'Mean model ms', 'Model errors', 'Parent']
TOOLS = ['Agent', 'Tool', 'Calls', 'Errors', 'Measured', 'Mean ms', 'Max ms', 'Pending / unknown']
ROOTS = ['Session', 'Last activity UTC', 'Agents', 'Turns', 'Input', 'Output', 'Cache read', 'Tool calls', 'Tool errors']
PRESETS = {'qwen4-strata-4x128k': '4×128K', 'qwen4-strata-2x128k': '2×128K',
           'qwen4-strata-256k': '256K', 'qwen4-strata': 'Solo',
           'qwen4-35b-a3b': 'Fallback', 'qwen4-35b-a3b-256k': 'Fallback 256K'}


def _utc(ts):
    return datetime.fromtimestamp(ts / 1000, timezone.utc).strftime('%Y-%m-%d %H:%M')


def snapshot(db):
    children = defaultdict(list)
    agents = defaultdict(list)
    tools = defaultdict(list)
    latest = defaultdict(int)
    for agent, parent in db.execute('SELECT id,parent FROM agents'):
        children[parent].append(agent)
    for agent, model, effort, *counts, ts in db.execute('''
            SELECT agent, model, effort, count(*), sum(output), sum(input), sum(cache_read), sum(cache_write),
                   round(avg(ttft),1), round(avg(ms),1), sum(failed), max(ts)
            FROM turns LEFT JOIN turn_efforts USING(id) GROUP BY agent, model, effort ORDER BY min(ts)'''):
        agents[agent].append([model, PRESETS.get(model), effort, *counts])
        latest[agent] = max(latest[agent], ts)
    for agent, tool, *counts, ts in db.execute('''
            SELECT agent, name, count(*), sum(failed), count(ms), round(avg(ms),1), round(max(ms),1),
                   count(*)-count(failed), max(coalesce(started,ts))
            FROM tools LEFT JOIN tool_timings USING(id) GROUP BY agent,name ORDER BY count(*) DESC, name'''):
        tools[agent].append([tool, *counts])
        latest[agent] = max(latest[agent], ts)
    sessions = []
    for root in children[None]:
        rows, calls = [], []
        stack = [(root, None, '1')]
        last = size = 0
        while stack:
            agent, parent, branch = stack.pop()
            label = f'{branch} · {agent[:8]}'
            last = max(last, latest[agent])
            size += 1
            for metrics in agents[agent] or [[None, None, None, 0, 0, 0, 0, 0, None, None, 0]]:
                rows.append([label, *metrics, parent])
            calls.extend([label, *r] for r in tools[agent])
            kids = sorted(children[agent], key=lambda k: (latest[k], k))
            stack.extend((child, label, f'{branch}.{n}') for n, child in reversed(list(enumerate(kids, 1))))
        if not last:
            continue
        summary = ['s' + root[:12], _utc(last), size, *(sum(r[i] for r in rows) for i in (4, 6, 5, 7)),
                   sum(r[2] for r in calls), sum(r[3] or 0 for r in calls)]
        sessions.append((summary, rows, calls))
    return sorted(sessions, key=lambda group: (group[0][1], group[0][0]), reverse=True)


def _table(number, title, y, columns, rows, filtered=True):
    panel = {'id': number, 'type': 'table', 'title': title,
             'gridPos': {'x': 0, 'y': y, 'w': 24, 'h': 10},
             'options': {'showHeader': True, 'enablePagination': True, 'frozenColumns': {'left': 1}},
             'fieldConfig': {'defaults': {'noValue': '—', 'custom': {'filterable': True}},
                             'overrides': [{'matcher': {'id': 'byName', 'options': field},
                                            'properties': [{'id': 'custom.width', 'value': width}]}
                                           for field, width in [('Agent', 175), ('Model', 181), ('Session', 160),
                                                                ('Last activity UTC', 189), ('Tool', 143), ('Parent', 175)]]},
             **_target(columns, rows)}
    if filtered:
        panel['transformations'] = [
            {'id': 'filterByValue', 'options': {'type': 'include', 'match': 'all', 'filters': [
                {'fieldName': 'Session', 'config': {'id': 'regex', 'options': {'value': '^${session:regex}$'}}}]}},
            {'id': 'filterFieldsByName', 'options': {'exclude': {'names': ['Session']}}},
        ]
    return panel


def build(sessions):
    doc = {'uid': 'omp-traces', 'title': 'OMP agent traces', 'tags': ['OMP', 'traces'], 'schemaVersion': 41,
           'editable': False, 'refresh': '', 'time': {'from': 'now-30m', 'to': 'now'}, 'panels': [],
           'links': [{'title': 'Worker health', 'type': 'link', 'url': '/d/strata-serving'},
                     {'title': 'Alerts', 'type': 'link', 'url': '/d/strata-alerts'}]}
    panels = doc['panels']
    intro = {'id': 1, 'title': 'Session explorer', 'type': 'text', 'gridPos': {'x': 0, 'y': 0, 'w': 24, 'h': 4},
             'options': {'mode': 'markdown', 'content': 'No retained OMP turns or tools yet.'}}
    panels.append(intro)
    if not sessions:
        return doc
    # Keep Grafana's embedded CSV bounded. The local explorer retains every indexed session.
    recent = []
    size = 0
    for group in sessions:
        size += len(group[1]) + len(group[2])
        if recent and size > 4000:
            break
        recent.append(group)
    intro['options']['content'] = (f'**{len(recent)} of {len(sessions)} sessions** · Search by UTC time or session key. '
        'Agent 1 is the root; 1.2 is its second child. Rows split by model and effort. '
        'Tool time and effort require the OMP extension. Missing values are unknown. '
        'The time picker applies only to worker speculation.')
    options = [(f'{s[1]} UTC · {s[0]} · {s[2]} agents', s[0]) for s, _, _ in recent]
    doc['templating'] = {'list': [{'name': 'session', 'label': 'Session', 'type': 'custom', 'multi': False,
        'query': ','.join(f'{text} : {key}' for text, key in options),
        'current': {'selected': True, 'text': options[0][0], 'value': options[0][1]}}]}
    panels.append(_table(2, 'Agent tree · tokens and latency', 4, ['Session', *AGENTS],
                         ([s[0], *r] for s, agents, _ in recent for r in agents)))
    if any(calls for _, _, calls in recent):
        panels.append(_table(3, 'Tools · execution time and failures', 14, ['Session', *TOOLS],
                             ([s[0], *r] for s, _, tools in recent for r in tools)))
    panels.append(_table(4, 'Retained sessions · newest first', 24, ROOTS, (s for s, _, _ in sessions[:1000]), False))
    source = {'type': 'prometheus', 'uid': 'strata-local-prometheus'}
    offered = 'sum(rate(vllm:spec_decode_num_draft_tokens_total{job="strata"}[5m]))'
    accepted = 'sum(rate(vllm:spec_decode_num_accepted_tokens_total{job="strata"}[5m]))'
    panels.append({'id': 5, 'title': 'Draft acceptance · live worker only, not attributed to this session',
                   'type': 'timeseries', 'gridPos': {'x': 0, 'y': 34, 'w': 24, 'h': 8}, 'datasource': source,
                   'fieldConfig': {'defaults': {'unit': 'percentunit', 'min': 0, 'max': 1}, 'overrides': []},
                   'targets': [{'refId': 'A', 'datasource': source, 'legendFormat': 'Accepted / offered',
                                'expr': f'{accepted} / ({offered} > 0)'}]})
    return doc


def explorer(path, sessions):
    payload = json.dumps([AGENTS, TOOLS, ROOTS, sessions], separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    content = PAGE.replace('TRACE_DATA', payload).encode()
    if path.exists() and path.read_bytes() == content:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            temp.write(content)
            temp.flush()
            Path(temp.name).replace(path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>OMP · Session explorer</title><style>
*{box-sizing:border-box}body{margin:0;padding:4vw;background:#0e151d;color:#eef6fa;font:15px system-ui}h1{font-size:35px;margin:6px 0 15px}p,small,summary{color:#aac0cf}small{color:#68e0c3;letter-spacing:2px}input{width:min(100%,520px);border:1px solid #536576;border-radius:8px;padding:12px;background:#111e2a;color:inherit;font:inherit}details{margin:12px 0;border-radius:12px;background:#15232f;border:1px solid #344655}summary{cursor:pointer;padding:18px;line-height:1.75}summary strong{color:#70e1c4;margin-right:18px}section{overflow:auto}h2{font-size:16px;margin:18px}table{width:100%;border-collapse:collapse;white-space:nowrap;font:13px monospace}tr:hover{background:#203649}td,th{padding:10px;text-align:right;border-top:1px solid #334654}td:first-child,th:first-child{text-align:left;color:#83dfca}th{color:#c3d6e0}.bad{color:#ffb786}
</style><small>OMP / PRIVATE METADATA</small><h1>Session explorer</h1>
<input type="search" aria-label="Search sessions" placeholder="Filter by UTC date, key, model, effort, preset or tool"> <span></span>
<p>Agent 1 is the root. 1.2 is its second child. Each model and effort has its own row. Dashes mean unavailable, not zero.</p><main></main>
<script>
const [agents,tools,roots,groups]=TRACE_DATA, main=document.querySelector('main'), search=document.querySelector('input');
function table(container,title,header,rows){const h=document.createElement('h2');h.textContent=title;container.append(h);
const section=document.createElement('section'),table=document.createElement('table');section.append(table);container.append(section);
for(const [i,row] of [header,...rows].entries()){const tr=table.insertRow();row.forEach((v,j)=>{const cell=document.createElement(i?'td':'th');cell.textContent=v??'—';
if(i&&j===0)cell.style.paddingLeft=10+16*(v.split(' ')[0].split('.').length-1)+'px';if(i&&/errors/i.test(header[j])&&v>0)cell.className='bad';tr.append(cell)})}}
function show(){main.replaceChildren();let n=0;const q=search.value.toLowerCase();for(const [s,a,t] of groups){if(q&&![s,...a,...t].some(row=>row.join(' ').toLowerCase().includes(q)))continue;
const d=document.createElement('details'),head=document.createElement('summary'),key=document.createElement('strong');key.textContent=s[0];head.append(key,s[1]+' UTC  ·  '+s[2]+' agents  ·  '+s[3]+' turns  ·  '+s[5]+' output tokens  ·  '+s[7]+' tools  ·  '+s[8]+' tool errors');d.append(head);main.append(d);
d.ontoggle=()=>{if(!d.open||d.children.length>1)return;table(d,'Agent tree',agents,a);if(t.length)table(d,'Tool performance',tools,t)};d.open=n++===0}
document.querySelector('span').textContent='  '+n+' sessions'}search.oninput=show;show();
</script></html>'''
