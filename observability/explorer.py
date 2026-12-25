"""Render a portable snapshot. All untrusted table values become text nodes."""
from datetime import datetime, timezone
import json
import re
import time


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')


def render(db, grafana=None):
    if grafana and not re.fullmatch(r'https?://(?:localhost|127\.0\.0\.1)(?::\d+)?/d/[\w/-]+', grafana):
        raise ValueError('expected local dashboard')
    now = time.time()
    health = []
    for port, updated, _, _, warning, failed in db.execute('SELECT * FROM health'):
        age = 'No successful sample' if not updated else 'Last sample ' + utc(updated) + ' UTC'
        if failed or not updated or now - updated > 60:
            age += ' · stale or unsupported'
        health.append(f':{port} · {age}' + (' · ' + warning if warning else ''))
    campaigns = []
    for run, rows in db.execute('SELECT run, rows FROM campaigns ORDER BY run'):
        campaigns.extend({'Run': run[:10], **row} for row in json.loads(rows))
    requests = []
    for key, start, data in db.execute('SELECT * FROM requests ORDER BY started DESC'):
        values = json.loads(data)
        row = {'Start UTC': utc(start), 'Request': key[:10], 'Finish': values['finish'],
               'Wall s': values['duration_s'], 'First engine token s': values['first_engine_token_s'],
               'Decode tok/s': values['decode_tok_s'], 'Prompt': values['prompt_total'],
               'Read': values['prompt_read'], 'Reused': values['reused'], 'Output': values['output_tokens'],
               'Drafts offered': values['drafts_offered'], 'Accepted': values['drafts_accepted']}
        if grafana:
            row['Grafana'] = f'{grafana}?from={int((start-60)*1000)}&to={int((start+(values["duration_s"] or 0)+60)*1000)}'
        requests.append(row)
    payload = json.dumps([campaigns, requests], allow_nan=False).replace('<', '\\u003c')
    return PAGE.replace('STAMP', utc(now)).replace('HEALTH', '<br>'.join(health) or 'No collection history').replace('DATASET', payload)


PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Strata · Inference evidence</title>
<style>
*{box-sizing:border-box}body{margin:4vw;background:#10171e;color:#eef6fa;font:15px system-ui}
header,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header{justify-content:space-between}
h1{font-size:clamp(24px,4vw,40px);margin:8px 0}p,small,span{color:#afc3cf;line-height:1.55}
small{letter-spacing:.13em;color:#69e0c2}section{margin:32px 0;background:#17232e;border:1px solid #334654;border-radius:14px;overflow:hidden}
nav{padding:16px}h2{font-size:18px;margin:0 auto 0 0}button,input{font:inherit;background:#101a23;color:inherit;border:1px solid #435866;border-radius:6px;padding:8px;max-width:100%}
button{cursor:pointer;color:#76e3ca}button:disabled{opacity:.4;cursor:default}div{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font:14px ui-monospace,monospace}
th,td{padding:12px;text-align:right;border-top:1px solid #30404c}th button{border:0;padding:0;background:none}tbody tr:hover{background:#263a49}a{color:#76e3ca}
</style><header><article><small>STRATA</small><h1>Inference evidence</h1></article><p>Snapshot · STAMP UTC<br>HEALTH</p></header>
<p>Recorded decisions only. Request history is best effort. First engine token includes queue and prefill, not client delivery. A dash means unavailable. Time overlap does not establish attribution.</p>
<template><section><nav><h2></h2><input type="search" placeholder="Filter rows"><span></span><button>Previous</button><button>Next</button></nav><div><table><thead><tr></tr></thead><tbody></tbody></table></div></section></template>
<script>
const groups=DATASET;
groups.forEach((rows,index)=>{
 const panel=document.querySelector('template').content.firstElementChild.cloneNode(true);
 const title=index?'Recent requests':'Campaign comparisons';
 panel.querySelector('h2').textContent=title;
 const input=panel.querySelector('input'),body=panel.querySelector('tbody');
 input.setAttribute('aria-label','Filter '+title);
 const [prev,next]=panel.querySelectorAll('nav button');
 const fields=new Set(rows.flatMap(row=>Object.keys(row)));
 const leading=index?['Start UTC','Request','Grafana']:['Run','Round','Comparison','Arm','Status','Decision','Recovery','Integrity'];
 const columns=[...leading.filter(k=>fields.delete(k)),...fields];
 let page=0, sortKey, sign=1, filtered=rows;
 function display(){
   body.replaceChildren();const start=page*25;
   panel.querySelector('span').textContent=filtered.length?`${start+1}–${Math.min(start+25,filtered.length)} of ${filtered.length}`:'No rows';
   prev.disabled=!page;next.disabled=start+25>=filtered.length;
   for(const row of filtered.slice(start,start+25)){
     const tr=body.insertRow();
     for(const key of columns){const cell=tr.insertCell();
       if(index && key==='Grafana'){const link=document.createElement('a');link.href=row[key];link.textContent='Window';cell.append(link)}
       else cell.textContent=row[key]??'—';
     }
   }
 }
 for(const key of columns){
   const th=document.createElement('th'),button=document.createElement('button');button.textContent=key;
   button.onclick=()=>{sign=sortKey===key?-sign:1;sortKey=key;
     rows.sort((a,b)=>{const x=a[key],y=b[key];
       if(x==null || y==null)return Number(x==null)-Number(y==null);
       return sign*(typeof x==='number' && typeof y==='number'?x-y:String(x).localeCompare(String(y),'en',{numeric:true}));
     });
     input.oninput();};th.append(button);panel.querySelector('tr').append(th);
 }
 input.oninput=()=>{page=0;const q=input.value.toLowerCase();filtered=q?rows.filter(r=>Object.values(r).join(' ').toLowerCase().includes(q)):rows;display()};
 prev.onclick=()=>{page--;display()};next.onclick=()=>{page++;display()};display();document.body.append(panel);
});
</script></html>'''
