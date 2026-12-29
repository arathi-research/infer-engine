"""Audit the released revision panel without retaining request contents."""
import deep256_campaign_exposure as exposure
import deep256_campaign_guard as guard
import deep256_campaign_placement as placement
import deep256_cta_evidence as cta
import deep256_isolation as isolation
from deep256_isolation import handoff
from deep256_panel import need
import deep256_revision_panel as panel
import deep256_revision_score as score


def native(text, rows):
    need(isinstance(text, str) and isinstance(rows, list) and len(rows) >= 3,
         'invalid native panel')
    need(all(isinstance(row, dict) for row in rows) and rows[0].get('name') == 'warm'
         and rows[-1].get('name') == 'tool' and
         all(isinstance(row.get('name'), str) and row['name'] and row['name'] not in ('warm', 'tool')
             for row in rows[1:-1]), 'wrong warm, writer or tool order')
    lines = [' '.join(line.split()) for line in text.splitlines()]
    profile = placement._profile(lines, gpu_misses=False)
    need(profile['pool_workers'] == 13 and profile['experts'] == 10240 and
         any(line.startswith('native dense: STRATA_Q8_INPLACE=1 packed 190 Q8_0 matrices in-place ')
             for line in lines), 'different packed loader or worker policy')
    summaries = list(exposure._summaries(text))
    need(len(summaries) == len(rows), 'incomplete native request evidence')
    offered_total = accepted_total = suffix_total = 0
    writer_offered = writer_accepted = writer_suffix = 0
    for index, (row, (counts, suffix)) in enumerate(zip(rows, summaries, strict=True)):
        prompt, reused, fresh, out, accepted, offered = counts
        native_row = row.get('native')
        need(prompt == fresh > 0 and reused == 0 and out > 0 and accepted <= min(offered, out)
             and exposure._matches(row, ('n', 'cached', 'out'), (prompt, reused, out))
             and exposure._matches(native_row, ('prompt_n', 'cache_n', 'predicted_n'),
                                   (fresh, reused, out)), 'request token count drift')
        if any(key in native_row for key in exposure._DRAFT_KEYS):
            need(exposure._matches(native_row, exposure._DRAFT_KEYS, (offered, accepted)),
                 'request draft count drift')
        else:
            need(offered == 0, 'missing request draft counts')
        suffix_offered = 0
        if suffix is not None:
            windows, suffix_accepted, suffix_offered = suffix
            need(0 < windows <= suffix_offered <= offered and
                 suffix_accepted <= min(suffix_offered, accepted) and
                 accepted - suffix_accepted <= offered - suffix_offered, 'invalid suffix counts')
            suffix_total += suffix_offered
        offered_total += offered
        accepted_total += accepted
        if 0 < index < len(rows) - 1:
            need(offered > 0, 'writer without draft offers')
            writer_offered += offered
            writer_accepted += accepted
            writer_suffix += suffix_offered
    need(0 < writer_suffix < writer_offered, 'missing stock writer draft exposure')

    # Ignore unrelated startup and connection diagnostics, but bind exactly one
    # decode counter to every completed request, including warm and tool.
    position = -1
    hit_seen = False
    for line in lines:
        if exposure._PROMPT.fullmatch(line):
            need(position < 0 or hit_seen, 'missing decode cache evidence')
            position += 1
            need(position < len(rows), 'extra native request')
            hit_seen = False
        elif line.startswith('strata serve: decode expert cache hit rate'):
            need(position >= 0 and not hit_seen, 'orphan or duplicate decode cache evidence')
            _, _, offloaded = placement.decode_counts(line)
            need(offloaded == 0, 'unexpected expert offload')
            hit_seen = True
    need(position == len(rows) - 1 and hit_seen, 'incomplete decode cache evidence')
    return dict(expert_slots=profile['expert_slots'], offered=offered_total,
                accepted=accepted_total, suffix_offered=suffix_total,
                writer_offered=writer_offered, writer_accepted=writer_accepted,
                writer_suffix_offered=writer_suffix)


def review(evidence, plan, start, finish, digest):
    boot = start['boot']
    before, after = handoff._restored(evidence, boot)
    need(before == plan['predecessor'] and guard._time(evidence.sealed('comparison/router-closed.json')['at']),
         'stock or listener handoff drift')
    isolation.verify_pollers(evidence, 'comparison/', start['at'], finish['at'], track=guard.REVISION)
    host = handoff._Host(evidence.sealed('comparison/paging.json'), boot, finish['elapsed'], clean=True)
    handoff._stock_release(evidence, before, host)
    owners = {before['invocation'], after['invocation']}
    arms, audits = {}, {}
    need({p.name for p in (evidence.run/'comparison').iterdir() if p.is_dir()} == set(panel.ORDER),
         'unexpected workers')
    for label in panel.ORDER:
        saved, text, proof = cta.released(evidence, plan, label, digest, host, owners, panel.rows)
        arms[label] = saved
        audits[label] = dict(native(text, panel.rows(saved)), **proof)
    result = score.score(arms, plan['spec']['bindings'], plan['cases'])
    if len({a['expert_slots'] for a in audits.values()}) != 1:
        result['passed'] = False
        result['reasons'].append('expert capacity changed')
    return dict(result, evidence=audits)
