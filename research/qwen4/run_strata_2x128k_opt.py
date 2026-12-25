#!/usr/bin/env python3
"""Sybil inference-optimisation-skill campaign for qwen4-strata-2x128k (2x128K concurrent coding subagents)."""
import concurrent.futures
import fcntl
import http.client
import json
import os
import secrets
import statistics
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from gpu_data_root import require_shared_data_root

HERE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
STAGE_V2 = HERE / 'stage-v2'
APP = Path.home() / 'app/infer-server'
sys.path[:0] = [str(STAGE_V2), str(Path.home() / 'dev/infer-server/scripts'), str(HERE)]
import compare_v2 as c2
import panel
from coord import set_gpu_state, set_worker
from run_phase2_strata import (
    KEY,
    TelemetrySampler,
    make_filler_prompt,
    read_gpu_free_mib,
    run_long_needles,
    run_omp_and_efforts,
    run_unified_panel,
    sse_chat,
    switch_local,
)

MODEL = 'qwen4-strata-2x128k'
RECEIPT = HERE / 'workers/strata-2x128k-opt.json'


def verify_two_slots():
    with closing(http.client.HTTPConnection('127.0.0.1', 8080, timeout=10)) as conn:
        conn.request('GET', '/slots', headers={'Authorization': 'Bearer ' + KEY})
        resp = conn.getresponse()
        assert resp.status == 200, f'/slots HTTP {resp.status}'
        rows = json.loads(resp.read())
    assert len(rows) == 2 and {r['id'] for r in rows} == {0, 1}, f'bad slots: {rows}'
    assert all(r['n_ctx'] == 131072 for r in rows), f'bad n_ctx: {rows}'
    return rows


def score_2x128k_arm(arm: str, label: str, log_dir: Path, *, full: bool = False):
    """Benchmark one qwen4-strata-2x128k arm: 2-agent concurrent coding, warm-prefix retention, and solo decode."""
    set_gpu_state('switching', active_arm=f'{MODEL}:{arm}', current_run_id=log_dir.name)
    load_s = switch_local(MODEL, {'QWEN4_STRATA_ARM': arm}, log_dir)
    slots = verify_two_slots()
    set_gpu_state('scoring', active_arm=f'{MODEL}:{arm}', current_run_id=log_dir.name)

    out = {'label': label, 'arm': arm, 'load_s': load_s, 'slots': slots, 'concurrent_pairs': [], 'solo': {}}
    with TelemetrySampler() as mon:
        # Warmup 1 short call per slot in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(sse_chat, MODEL, [panel.message('user', f'Warmup {i}: reply ok.')], max_tokens=16)
                for i in range(2)
            ]
            for f in futs:
                f.result()

        # 1. Four concurrent 2-agent pairs:
        # Pair A & B: long realistic coding generation (~280 tokens each) simultaneously
        # Pair C & D: exact scored coding tasks from panel.TASKS simultaneously (verifies correctness under batching!)
        pair_specs = [
            (
                'code_gen_pair_1',
                f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 implementation of a thread-safe LRU cache with TTL expiration using a doubly linked list. Output code only.',
                f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 implementation of a binary min-heap priority queue supporting push, pop, peek, and decrease-key. Output code only.',
                320, None, None,
            ),
            (
                'code_gen_pair_2',
                f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 token-bucket rate limiter class supporting burst capacity, async wait, and per-key buckets. Output code only.',
                f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 trie (prefix tree) supporting insert, search, starts_with, delete, and autocomplete top-k. Output code only.',
                320, None, None,
            ),
            (
                'scored_tasks_0_1',
                panel.LANG + panel.TASKS[0][2],
                panel.LANG + panel.TASKS[1][2],
                384, panel.TASKS[0], panel.TASKS[1],
            ),
            (
                'scored_tasks_2_3',
                panel.LANG + panel.TASKS[2][2],
                panel.LANG + panel.TASKS[3][2],
                384, panel.TASKS[2], panel.TASKS[3],
            ),
        ]

        agg_rates = []
        per_agent_rates = []
        ttfts = []
        all_scored_ok = True

        for pname, p0, p1, max_tok, t0_spec, t1_spec in pair_specs:
            t_start = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f0 = ex.submit(sse_chat, MODEL, [panel.message('user', p0)], max_tokens=max_tok)
                f1 = ex.submit(sse_chat, MODEL, [panel.message('user', p1)], max_tokens=max_tok)
                r0, r1 = f0.result(), f1.result()
            wall_both = time.monotonic() - t_start
            c0 = (r0['usage'] or {}).get('completion_tokens', 0)
            c1 = (r1['usage'] or {}).get('completion_tokens', 0)
            # True decode-phase aggregate tok/s across both simultaneous streams
            decode_wall = max(wall_both - min(r0['ttft_s'], r1['ttft_s']), 1e-6)
            agg_tps = round((c0 + c1) / decode_wall, 2)
            wall_agg_tps = round((c0 + c1) / max(wall_both, 1e-6), 2)
            ok0 = ok1 = True
            if t0_spec is not None:
                ok0, _ = panel.code_score(r0['content'], t0_spec)
                ok1, _ = panel.code_score(r1['content'], t1_spec)
                all_scored_ok = all_scored_ok and ok0 and ok1
            if pname.startswith('code_gen_pair'):
                agg_rates.append(agg_tps)
                per_agent_rates.extend([r0['wall_decode_tps'], r1['wall_decode_tps']])
            ttfts.extend([r0['ttft_s'], r1['ttft_s']])
            out['concurrent_pairs'].append({
                'pair': pname,
                'wall_both_s': round(wall_both, 3),
                'tokens': [c0, c1],
                'agg_decode_tps': agg_tps,
                'wall_agg_tps': wall_agg_tps,
                'per_agent_tps': [r0['wall_decode_tps'], r1['wall_decode_tps']],
                'ttfts_s': [r0['ttft_s'], r1['ttft_s']],
                'correct': [ok0, ok1],
            })

        # 2. Warm-prefix interleaving test (main 12K chat -> subagent 4K task -> main 12K follow-up)
        # Note: pass cache_prompt=True here specifically to test KV prefix retention!
        shared_prefix = make_filler_prompt('KVCACHE-KEEP-42', 12000)
        m1 = sse_chat(
            MODEL,
            [panel.message('user', shared_prefix)],
            max_tokens=32,
            extra={'cache_prompt': True},
        )
        sub = sse_chat(
            MODEL,
            [panel.message('user', make_filler_prompt('SUBAGENT-99', 4096))],
            max_tokens=32,
            extra={'cache_prompt': True},
        )
        m2 = sse_chat(
            MODEL,
            [
                panel.message('user', shared_prefix),
                panel.message('assistant', m1['content']),
                panel.message('user', 'Confirm the verification key again in one token.'),
            ],
            max_tokens=32,
            extra={'cache_prompt': True},
        )
        m2_cached = ((m2['usage'] or {}).get('prompt_tokens_details') or {}).get('cached_tokens', 0)
        out['prefix_retention'] = {
            'main_turn1_prompt_tokens': (m1['usage'] or {}).get('prompt_tokens'),
            'main_turn1_ttft_s': m1['ttft_s'],
            'subagent_ttft_s': sub['ttft_s'],
            'main_turn2_prompt_tokens': (m2['usage'] or {}).get('prompt_tokens'),
            'main_turn2_cached_tokens': m2_cached,
            'main_turn2_ttft_s': m2['ttft_s'],
            'retained_ok': (m2_cached >= 8000 and m2['ttft_s'] < m1['ttft_s'] * 0.5),
        }

        # 3. Solo 1-agent decode check (confirm solo MTP path remains fast)
        r_solo_code = sse_chat(
            MODEL,
            [panel.message('user', f'Run {secrets.token_hex(3)}. Write a clean Python 3 balanced AVL tree implementation with insert and in-order traversal. Output code only.')],
            max_tokens=320,
        )
        r_solo_prose = sse_chat(
            MODEL,
            [panel.message('user', f'Run {secrets.token_hex(3)}. Explain how MVCC snapshot isolation works in PostgreSQL in about 220 words of clear technical prose.')],
            max_tokens=320,
        )
        out['solo'] = {
            'code_decode_tps': r_solo_code['wall_decode_tps'],
            'prose_decode_tps': r_solo_prose['wall_decode_tps'],
            'code_ttft_s': r_solo_code['ttft_s'],
        }

        # 4. Concurrent 2x32K soak when full=True
        if full:
            n0, n1 = secrets.token_hex(7), secrets.token_hex(7)
            p0 = make_filler_prompt(n0, 32768)
            p1 = make_filler_prompt(n1, 32768)
            ts = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f0 = ex.submit(sse_chat, MODEL, [panel.message('user', p0)], max_tokens=32, timeout=240)
                f1 = ex.submit(sse_chat, MODEL, [panel.message('user', p1)], max_tokens=32, timeout=240)
                sr0, sr1 = f0.result(), f1.result()
            swall = round(time.monotonic() - ts, 2)
            g0 = sr0['content'].strip().strip('`').strip()
            g1 = sr1['content'].strip().strip('`').strip()
            out['concurrent_2x32k'] = {
                'wall_both_s': swall,
                'prompt_tokens': [(sr0['usage'] or {}).get('prompt_tokens'), (sr1['usage'] or {}).get('prompt_tokens')],
                'ttfts_s': [sr0['ttft_s'], sr1['ttft_s']],
                'exact_ok': [g0 == n0, g1 == n1],
                'passed': (g0 == n0 and g1 == n1),
            }

    out['memory'] = mon.summary()
    out['summary'] = {
        'concurrent_agg_decode_tps': round(statistics.mean(agg_rates), 2),
        'concurrent_per_agent_median_tps': round(statistics.median(per_agent_rates), 2),
        'solo_code_tps': out['solo']['code_decode_tps'],
        'solo_prose_tps': out['solo']['prose_decode_tps'],
        'median_ttft_s': round(statistics.median(ttfts), 4),
        'scored_coding_ok': all_scored_ok,
        'prefix_retained_ok': out['prefix_retention']['retained_ok'],
        'main_turn2_cached_tokens': out['prefix_retention']['main_turn2_cached_tokens'],
        'gpu_free_min_mib': out['memory']['gpu_free_min_mib'],
        'ram_avail_min_gib': out['memory']['host_available_min_gib'],
        'floors_ok': out['memory']['floors_ok'],
    }
    print(f"2X128K_SCORE [{label}] ({arm}):", json.dumps(out['summary']), flush=True)
    return out


def aba_compare(control_arm, cand_arm, name, log_dir):
    """Sybil A/B/A comparison: A1 -> B -> A2; candidate wins iff it beats BOTH A1 and A2 beyond noise with floors_ok."""
    print(f"\n=== ABA [{name}]: {control_arm} vs {cand_arm} ===", flush=True)
    a1 = score_2x128k_arm(control_arm, f'{name}_A1', log_dir)
    try:
        b = score_2x128k_arm(cand_arm, f'{name}_B', log_dir)
    except Exception as exc:
        print(f"ABA [{name}] CANDIDATE FAILED: {exc}", flush=True)
        return {'name': name, 'control': control_arm, 'candidate': cand_arm, 'passed': False, 'error': str(exc), 'A1': a1}
    a2 = score_2x128k_arm(control_arm, f'{name}_A2', log_dir)

    a1_t = a1['summary']['concurrent_agg_decode_tps']
    b_t = b['summary']['concurrent_agg_decode_tps']
    a2_t = a2['summary']['concurrent_agg_decode_tps']
    noise = abs(a1_t - a2_t) / max(min(a1_t, a2_t), 1e-6)
    worst_gain = (b_t - max(a1_t, a2_t)) / max(max(a1_t, a2_t), 1e-6)

    # Also check solo speed doesn't regress >3%
    solo_ctrl = min(a1['summary']['solo_code_tps'], a2['summary']['solo_code_tps'])
    solo_gain = (b['summary']['solo_code_tps'] - solo_ctrl) / max(solo_ctrl, 1e-6)

    valid = (b['summary']['floors_ok'] and b['summary']['scored_coding_ok'])
    passed = valid and (b_t > max(a1_t, a2_t)) and (worst_gain > max(noise, 0.015)) and (solo_gain >= -0.05)
    res = {
        'name': name,
        'control': control_arm,
        'candidate': cand_arm,
        'passed': passed,
        'valid': valid,
        'a1_agg_tps': a1_t,
        'b_agg_tps': b_t,
        'a2_agg_tps': a2_t,
        'noise': round(noise, 4),
        'worst_gain': round(worst_gain, 4),
        'solo_gain': round(solo_gain, 4),
        'b_gpu_free_mib': b['summary']['gpu_free_min_mib'],
        'A1': a1, 'B': b, 'A2': a2,
    }
    print(f"ABA_VERDICT [{name}]: passed={passed} A1={a1_t} B={b_t} A2={a2_t} worst_gain={worst_gain:+.2%} noise={noise:.2%} vram_free={b['summary']['gpu_free_min_mib']}MiB", flush=True)
    return res


def run_parallel_omp_subagents(work_dir: Path):
    """Launch TWO real omp --model infer/qwen4-strata-2x128k read-tool agents simultaneously."""
    w0, w1 = secrets.token_hex(10), secrets.token_hex(10)
    (work_dir / 'sub0.txt').write_text(f'AGENT0_KEY={w0}\n')
    (work_dir / 'sub1.txt').write_text(f'AGENT1_KEY={w1}\n')

    def run_one(fname, expected):
        t0 = time.monotonic()
        p = subprocess.run([
            'omp', '--cwd', str(work_dir), '--model', f"{os.environ.get('INFER_OMP_PROVIDER', 'infer')}/{MODEL}",
            '--no-session', '--no-context-files', '--no-rules', '--no-title',
            '--no-tools', '--tools', 'read', '--offline', '--thinking', 'low',
            '--max-time', '60', '--system-prompt', 'You can read files. Answer concisely.',
            '-p', f'Read {fname} using the read tool and return only the key value.',
        ], capture_output=True, text=True, timeout=75)
        return {'file': fname, 'rc': p.returncode, 'ok': (p.returncode == 0 and expected in p.stdout), 'wall_s': round(time.monotonic() - t0, 2)}

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(run_one, 'sub0.txt', w0)
        f1 = ex.submit(run_one, 'sub1.txt', w1)
        r0, r1 = f0.result(), f1.result()
    res = {'wall_both_s': round(time.monotonic() - t0, 2), 'agents': [r0, r1], 'passed': r0['ok'] and r1['ok']}
    print('PARALLEL_OMP_SUBAGENTS:', json.dumps(res), flush=True)
    return res


def main():
    os.umask(0o077)
    started = time.time()
    d = HERE / f'strata-2x128k-opt-{time.time_ns()}'
    d.mkdir(mode=0o700)
    set_worker('strata-2x128k-opt', status='running', pid=os.getpid(), receipt=str(RECEIPT))

    out = {'status': 'running', 'work_dir': str(d), 'aba_runs': [], 'winner': None, 'qualification': None}

    require_shared_data_root()

    with c2.CAMPAIGN.open('rb') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = c2.live()
        c2.idle(original)
        try:
            # Ordered single-lever optimization campaign (Sybil stopping rule: stop after 3 successive non-wins)
            winner = 'mtp1-sp4-mq4all-bmtp0-kvk8v4-vr2048-pw13-pleram'
            no_win_streak = 0

            # Lever 1: --batch-mtp ON vs OFF
            r1 = aba_compare(winner, 'mtp1-sp4-mq4all-bmtp1-kvk8v4-vr2048-pw13-pleram', 'L1_batch_mtp', d)
            out['aba_runs'].append(r1)
            if r1['passed']:
                winner = r1['candidate']
                no_win_streak = 0
            else:
                no_win_streak += 1

            # Lever 2: Fused batched kernels (STRATA_BATCH_ATTN_ROWS=1 + STRATA_BATCH_GDN_GROUPS=1)
            cand_ba = winner.replace('-kv', '-ba1-kv')
            r2 = aba_compare(winner, cand_ba, 'L2_fused_batch_kernels', d)
            out['aba_runs'].append(r2)
            if r2['passed']:
                winner = r2['candidate']
                no_win_streak = 0
            else:
                no_win_streak += 1

            # Lever 3a: KV quant int8 (higher precision if VRAM floor holds)
            cand_int8 = winner.replace('-kvk8v4', '-kvint8')
            r3a = aba_compare(winner, cand_int8, 'L3a_kv_int8', d)
            out['aba_runs'].append(r3a)
            if r3a['passed']:
                winner = r3a['candidate']
                no_win_streak = 0
            else:
                no_win_streak += 1

            # Lever 3b: KV quant q4_0 (frees ~1.2 GiB VRAM for expert cache)
            if no_win_streak < 3:
                cand_q4 = winner.replace('-kvk8v4', '-kvq4_0').replace('-kvint8', '-kvq4_0')
                r3b = aba_compare(winner, cand_q4, 'L3b_kv_q4_0', d)
                out['aba_runs'].append(r3b)
                if r3b['passed']:
                    winner = r3b['candidate']
                    no_win_streak = 0
                else:
                    no_win_streak += 1

            # Lever 4: Pool workers 8 (P-cores only) vs 13
            if no_win_streak < 3:
                cand_pw8 = winner.replace('-pw13', '-pw8')
                r4 = aba_compare(winner, cand_pw8, 'L4_pool_workers_8', d)
                out['aba_runs'].append(r4)
                if r4['passed']:
                    winner = r4['candidate']
                    no_win_streak = 0
                else:
                    no_win_streak += 1

            out['winner'] = winner
            out['no_win_streak'] = no_win_streak

            # Full qualification of the winning 2x128K arm:
            # 1) Full 2x128K score + concurrent 2x32K soak
            # 2) Full 164-case unified panel
            # 3) 65K & 128K exact-key needles
            # 4) 2 simultaneous real omp subagents + 4-level Qwen4 reasoning efforts
            print(f"\n=== QUALIFYING 2x128K WINNER: {winner} ===", flush=True)
            full_score = score_2x128k_arm(winner, 'QUAL_winner_full', d, full=True)
            set_gpu_state('qualifying', active_arm=f'{MODEL}:{winner}', current_run_id=d.name)
            panel_164 = run_unified_panel(MODEL, f'QUAL_164_{winner}', include_32k=True)
            needles = run_long_needles(MODEL, [65536, 128000])
            omp_parallel = run_parallel_omp_subagents(d)
            omp_efforts = run_omp_and_efforts(MODEL, d)

            out['qualification'] = {
                'arm': winner,
                'full_concurrent_score': full_score,
                'panel_164': panel_164['summary'],
                'needles': needles,
                'parallel_omp_subagents': omp_parallel,
                'omp_and_efforts': omp_efforts,
                'passed': (
                    full_score['summary']['floors_ok']
                    and full_score['summary']['scored_coding_ok']
                    and full_score['concurrent_2x32k']['passed']
                    and panel_164['summary']['all_correct']
                    and all(r['exact_ok'] and r['gpu_free_mib'] >= 1536 for r in needles)
                    and omp_parallel['passed']
                    and omp_efforts['all_passed']
                ),
            }
            out['status'] = 'completed'
        except Exception as exc:
            out['status'] = 'failed'
            out['error'] = repr(exc)
            raise
        finally:
            set_gpu_state('switching', active_arm='e4-t13-u256', current_run_id=d.name + '-restore')
            switch_local('qwen4-35b-a3b', {'QWEN4_TRIAL_ARM': 'e4-t13-u256'}, d)
            set_gpu_state('idle', active_arm='e4-t13-u256')
            out['elapsed_s'] = round(time.time() - started, 2)
            RECEIPT.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
            set_worker('strata-2x128k-opt', status=out['status'], receipt=str(RECEIPT), winner=out.get('winner'))
            print('\nSTRATA_2X128K_OPT_DONE ' + str(RECEIPT), flush=True)


if __name__ == '__main__':
    main()
