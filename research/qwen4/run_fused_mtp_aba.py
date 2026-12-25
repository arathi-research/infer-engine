#!/usr/bin/env python3
"""Sybil A/B/A GPU benchmark for patched STRATA_BATCH_MTP_FUSED=1 binary on infer.

Tests `$INFER_DATA_DIR/qwen4-trial/strata/build/fused-mtp/strata` (which adds
`native_experts_` support to `MtpDrafter::record_rest_slots()`) without touching
the sealed `$INFER_DATA_DIR/qwen4-trial/strata/build/helpfix/strata` binary.

Experiments:
  1. 2x128K (kvr16384, --vram-reserve-mib 2048):
       A1 (STRATA_BATCH_MTP_FUSED=0) -> B (STRATA_BATCH_MTP_FUSED=1) -> A2 (STRATA_BATCH_MTP_FUSED=0)
  2. 4x128K (kvr16384, --vram-reserve-mib 2200, bumped to 2304 if A1 free VRAM < 1536 MiB):
       A1 (STRATA_BATCH_MTP_FUSED=0) -> B (STRATA_BATCH_MTP_FUSED=1) -> A2 (STRATA_BATCH_MTP_FUSED=0)
  2b. If Exp 2 B beats A1 & A2 cleanly (and passes 152/152 + >=1536 MiB free VRAM):
       Quick A/B adding STRATA_BATCH_MTP_ATTN_SLOTS=1 on top of B (and =0 check if B auto-enabled it).
  Full qualification on the winning 4x128K config:
       4x parallel code decode, 4x8K prefill, solo code/prose, 4x shared-4K prefix retention,
       4x simultaneous scored coding (152/152), 65K & 128K exact-key needles, VRAM/RAM/swap floors.

Holds both campaign & switch locks and ALWAYS restores qwen4-35b-a3b (e4-t13-u256) in finally.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import fcntl
import json
import os
import re
import secrets
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from gpu_data_root import require_shared_data_root

HERE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
SCRIPTS = Path.home() / 'dev/infer-server/scripts'
sys.path[:0] = [str(HERE / 'stage-v2'), str(SCRIPTS), str(HERE)]

import panel  # noqa: E402
import run_strata_parallel_opt as opt  # noqa: E402
from coord import set_gpu_state, set_worker  # noqa: E402

FUSED_STRATA_EXE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/strata/build/fused-mtp/strata')
SEALED_STRATA_EXE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/strata/build/helpfix/strata')
RECEIPT = HERE / 'workers/strata-fused-mtp-aba.json'

VRAM_FLOOR_MIB = opt.VRAM_FLOOR_MIB
RAM_FLOOR_GIB = opt.RAM_FLOOR_GIB


class StopCampaignError(RuntimeError):
    """Raised on crash, non-finite logits, fused-MTP error, or accuracy regression."""


def validate_fused_runtime(strata_exe: Path) -> list[str]:
    missing = opt.validate_runtime_files()
    if not strata_exe.is_file() or strata_exe.stat().st_size == 0:
        missing.append(f'missing_or_empty:{strata_exe}')
    elif not os.access(strata_exe, os.X_OK):
        missing.append(f'not_executable:{strata_exe}')
    return missing


def build_fused_candidate(
    name: str,
    *,
    strata_exe: Path,
    parallel: int,
    max_context: int,
    kv: str = 'k8v4',
    vram_reserve_mib: int = 2048,
    kv_resident: int | None = 16384,
    extra_env: dict[str, str] | None = None,
    model_name: str | None = None,
) -> dict:
    cand = opt.build_strata_candidate(
        name,
        parallel=parallel,
        max_context=max_context,
        kv=kv,
        vram_reserve_mib=vram_reserve_mib,
        kv_resident=kv_resident,
        extra_env=extra_env,
        model_name=model_name,
    )
    cand['strata_exe'] = str(strata_exe)
    return cand


class FusedStrataServer(opt.DirectStrataServer):
    """DirectStrataServer subclass that explicitly injects cand['strata_exe'] into native-config.json."""

    def start(self) -> FusedStrataServer:
        self.run_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(self.run_dir, 0o700)
        cfg = opt.make_native_config_dict(self.cand, self.api_key, self.run_dir)
        exe = str(self.cand.get('strata_exe') or FUSED_STRATA_EXE)
        cfg['exe'] = exe
        self.config_path.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
        os.chmod(self.config_path, 0o600)
        env = opt.make_spawn_env(self.cand, self.run_dir)
        self.server_log_fh = self.server_log_path.open('wb')
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            [str(opt._PYTHON), '-B', str(opt._PICKER_NATIVE_PY), str(self.config_path)],
            cwd=str(self.run_dir),
            env=env,
            stdout=self.server_log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            self._wait_ready()
        except Exception:
            self.stop()
            raise
        self.load_s = round(time.monotonic() - t0, 2)
        expected_ids = set(range(self.cand['parallel']))
        got_ids = {int(r['id']) for r in self.slots}
        if got_ids != expected_ids:
            self.stop()
            raise RuntimeError(
                f"Slot count mismatch for {self.cand['name']}: expected {sorted(expected_ids)}, got {self.slots}"
            )
        if not all(int(r['n_ctx']) == self.cand['max_context'] for r in self.slots):
            self.stop()
            raise RuntimeError(
                f"Slot n_ctx mismatch for {self.cand['name']}: expected {self.cand['max_context']}, got {self.slots}"
            )
        return self


def parse_fused_strata_logs(engine_log_path: Path, server_log_path: Path) -> dict:
    res = opt.parse_strata_logs(engine_log_path, server_log_path)
    eng_txt = engine_log_path.read_text(encoding='utf-8', errors='replace') if engine_log_path.is_file() else ''
    srv_txt = server_log_path.read_text(encoding='utf-8', errors='replace') if server_log_path.is_file() else ''
    both = eng_txt + '\n' + srv_txt

    m_active = re.findall(
        r'strata mtp: STRATA_BATCH_MTP_FUSED=1 active \(chunk_cap=(\d+), staging ([0-9.]+) MiB, attn_slots=([^)]+)\)',
        both,
    )
    err_batch_mtp = re.findall(r'ERR batch MTP[^\n]*', both)
    err_mtp_batch = re.findall(r'mtp batch:[^\n]*', both)
    nonfinite_both = re.findall(r'non-finite logits', both)
    mtp_lines = [ln.strip() for ln in eng_txt.splitlines() if 'strata mtp:' in ln][:25]

    res.update({
        'fused_mtp_active': bool(m_active),
        'fused_mtp_active_count': len(m_active),
        'fused_mtp_chunk_cap': int(m_active[-1][0]) if m_active else None,
        'fused_mtp_staging_mib': float(m_active[-1][1]) if m_active else None,
        'fused_mtp_attn_slots': m_active[-1][2].strip() if m_active else None,
        'fused_mtp_errors': len(err_batch_mtp),
        'fused_mtp_error_lines': err_batch_mtp[:10],
        'mtp_batch_errors': len(err_mtp_batch),
        'mtp_batch_error_lines': err_mtp_batch[:10],
        'nonfinite_events': max(res.get('nonfinite_events', 0), len(nonfinite_both)),
        'mtp_log_lines': mtp_lines,
    })
    return res


def assert_no_hard_failure(label: str, cand: dict, logs: dict, scored_ok: bool, scored_str: str) -> None:
    if logs['nonfinite_events'] > 0:
        raise StopCampaignError(f"[{label}] non-finite logits detected: {logs['nonfinite_events']}")
    if logs['fused_mtp_errors'] > 0 or logs['mtp_batch_errors'] > 0:
        raise StopCampaignError(
            f"[{label}] fused MTP error detected: err={logs['fused_mtp_error_lines']} "
            f"mtp_batch={logs['mtp_batch_error_lines']}"
        )
    if not scored_ok:
        raise StopCampaignError(f"[{label}] coding accuracy regression: {scored_str}")
    want_fused = str((cand.get('extra_env') or {}).get('STRATA_BATCH_MTP_FUSED', '0')) not in ('', '0')
    if want_fused and not logs['fused_mtp_active']:
        raise StopCampaignError(
            f"[{label}] STRATA_BATCH_MTP_FUSED=1 did NOT activate in engine.log! "
            f"mtp_lines={logs['mtp_log_lines']}"
        )
    if not want_fused and logs['fused_mtp_active']:
        raise StopCampaignError(f"[{label}] STRATA_BATCH_MTP_FUSED unexpectedly active when disabled!")


# ---------------------------------------------------------------------------
# Experiment 1: 2x128K A/B/A arm scorer
# ---------------------------------------------------------------------------
def score_2x128k_arm(cand: dict, label: str, api_key: str, work_dir: Path) -> dict:
    run_dir = work_dir / f"{label}_{cand['name']}_{time.monotonic_ns()}"
    model = cand['model_name']
    set_gpu_state('switching', active_arm=cand['name'], current_run_id=run_dir.name)
    out = {
        'label': label,
        'candidate': cand['name'],
        'strata_exe': cand['strata_exe'],
        'parallel': cand['parallel'],
        'max_context': cand['max_context'],
        'kv': cand['kv'],
        'kv_resident': cand['kv_resident'],
        'vram_reserve_mib': cand['vram_reserve_mib'],
        'extra_env': cand['extra_env'],
        'concurrent_pairs': [],
    }
    with FusedStrataServer(cand, api_key, run_dir) as srv:
        out['load_s'] = srv.load_s
        out['slots'] = srv.slots
        set_gpu_state('scoring', active_arm=cand['name'], current_run_id=run_dir.name)
        with opt.TelemetrySampler(watched_pid=srv.proc.pid if srv.proc else None) as mon:
            # 0. Warmup 2 slots concurrently
            bar = threading.Barrier(2)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                futs = [
                    ex.submit(
                        opt.sse_chat_direct, api_key, model,
                        [panel.message('user', f'Warmup {i}: reply ok.')],
                        max_tokens=16, barrier=bar,
                    )
                    for i in range(2)
                ]
                for f in futs:
                    f.result()

            # 1. Two long concurrent coding pairs + two scored coding pairs (all 4 panel.TASKS = 152 cases)
            pair_specs = [
                (
                    'code_gen_pair_1',
                    f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 thread-safe LRU cache with TTL expiration using a doubly linked list. Output code only.',
                    f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 binary min-heap priority queue supporting push, pop, peek, and decrease-key. Output code only.',
                    320, None, None,
                ),
                (
                    'code_gen_pair_2',
                    f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 token-bucket rate limiter supporting burst capacity, async wait, and per-key buckets. Output code only.',
                    f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 trie (prefix tree) supporting insert, search, starts_with, delete, and autocomplete top-k. Output code only.',
                    320, None, None,
                ),
                ('scored_tasks_0_1', panel.LANG + panel.TASKS[0][2], panel.LANG + panel.TASKS[1][2], 384, panel.TASKS[0], panel.TASKS[1]),
                ('scored_tasks_2_3', panel.LANG + panel.TASKS[2][2], panel.LANG + panel.TASKS[3][2], 384, panel.TASKS[2], panel.TASKS[3]),
            ]
            agg_rates, per_agent_rates, ttfts, overlap_ratios = [], [], [], []
            all_scored_ok = True
            passed_cases = total_cases = 0
            scored_details = []
            for pname, p0, p1, max_tok, t0_spec, t1_spec in pair_specs:
                bar = threading.Barrier(2)
                t_start = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    f0 = ex.submit(opt.sse_chat_direct, api_key, model, [panel.message('user', p0)], max_tokens=max_tok, barrier=bar)
                    f1 = ex.submit(opt.sse_chat_direct, api_key, model, [panel.message('user', p1)], max_tokens=max_tok, barrier=bar)
                    r0, r1 = f0.result(), f1.result()
                ov = opt.compute_overlap_metrics([r0, r1], t_start)
                ok0 = ok1 = True
                if t0_spec is not None:
                    ok0, m0 = panel.code_score(r0['content'], t0_spec)
                    ok1, m1 = panel.code_score(r1['content'], t1_spec)
                    all_scored_ok = all_scored_ok and ok0 and ok1
                    passed_cases += m0.get('passed', 0) + m1.get('passed', 0)
                    total_cases += m0['case_count'] + m1['case_count']
                    scored_details.append({'task': t0_spec[0], 'ok': ok0, **m0})
                    scored_details.append({'task': t1_spec[0], 'ok': ok1, **m1})
                if pname.startswith('code_gen_pair'):
                    agg_rates.append(ov['agg_decode_tps'])
                    per_agent_rates.extend(ov['per_agent_tps'])
                    overlap_ratios.append(ov['all_n_overlap_ratio'])
                ttfts.extend(ov['ttfts_s'])
                out['concurrent_pairs'].append({'pair': pname, **ov, 'correct': [ok0, ok1]})
            out['scored_coding'] = {
                'passed_cases': passed_cases,
                'total_cases': total_cases,
                'all_correct': all_scored_ok and passed_cases == total_cases,
                'tasks': scored_details,
            }

            # 2. Prefix retention check (12K main -> 4K subagent -> 12K follow-up)
            shared_prefix = opt.make_filler_prompt('KVCACHE-KEEP-42', 12000)
            m1 = opt.sse_chat_direct(api_key, model, [panel.message('user', shared_prefix)], max_tokens=32, extra={'cache_prompt': True})
            sub = opt.sse_chat_direct(api_key, model, [panel.message('user', opt.make_filler_prompt('SUBAGENT-99', 4096))], max_tokens=32, extra={'cache_prompt': True})
            m2 = opt.sse_chat_direct(
                api_key, model,
                [
                    panel.message('user', shared_prefix),
                    panel.message('assistant', m1['content']),
                    panel.message('user', 'Confirm the verification key again in one token.'),
                ],
                max_tokens=32,
                extra={'cache_prompt': True},
            )
            out['prefix_retention'] = {
                'main_turn1_prompt_tokens': m1['prompt_tokens'],
                'main_turn1_ttft_s': m1['ttft_s'],
                'subagent_ttft_s': sub['ttft_s'],
                'main_turn2_prompt_tokens': m2['prompt_tokens'],
                'main_turn2_cached_tokens': m2['cached_tokens'],
                'main_turn2_ttft_s': m2['ttft_s'],
                'retained_ok': (m2['cached_tokens'] >= 8000 and m2['ttft_s'] < m1['ttft_s'] * 0.5),
            }

            # 3. Solo 1-agent decode check
            r_solo_code = opt.sse_chat_direct(
                api_key, model,
                [panel.message('user', f'Run {secrets.token_hex(3)}. Write a clean Python 3 balanced AVL tree implementation with insert and in-order traversal. Output code only.')],
                max_tokens=320,
            )
            r_solo_prose = opt.sse_chat_direct(
                api_key, model,
                [panel.message('user', f'Run {secrets.token_hex(3)}. Explain how MVCC snapshot isolation works in PostgreSQL in about 220 words of clear technical prose.')],
                max_tokens=320,
            )
            out['solo'] = {
                'code_decode_tps': r_solo_code['wall_decode_tps'],
                'prose_decode_tps': r_solo_prose['wall_decode_tps'],
                'code_ttft_s': r_solo_code['ttft_s'],
                'prose_ttft_s': r_solo_prose['ttft_s'],
            }

        out['memory'] = mon.summary()
    out['engine_logs'] = parse_fused_strata_logs(run_dir / 'engine.log', run_dir / 'server.log')
    scored_str = f"{passed_cases}/{total_cases}"
    out['summary'] = {
        'concurrent_agg_decode_tps': round(statistics.mean(agg_rates), 2),
        'concurrent_per_agent_median_tps': round(statistics.median(per_agent_rates), 2),
        'overlap_2x_ratio': round(statistics.mean(overlap_ratios), 4),
        'solo_code_tps': out['solo']['code_decode_tps'],
        'solo_prose_tps': out['solo']['prose_decode_tps'],
        'median_ttft_s': round(statistics.median(ttfts), 4),
        'scored_cases': scored_str,
        'scored_coding_ok': out['scored_coding']['all_correct'],
        'prefix_retained_ok': out['prefix_retention']['retained_ok'],
        'prefix_cached_tokens': out['prefix_retention']['main_turn2_cached_tokens'],
        'resident_experts': out['engine_logs']['resident_experts'],
        'resident_pct': out['engine_logs']['resident_pct'],
        'fused_mtp_active': out['engine_logs']['fused_mtp_active'],
        'fused_mtp_chunk_cap': out['engine_logs']['fused_mtp_chunk_cap'],
        'fused_mtp_staging_mib': out['engine_logs']['fused_mtp_staging_mib'],
        'fused_mtp_attn_slots': out['engine_logs']['fused_mtp_attn_slots'],
        'fused_mtp_errors': out['engine_logs']['fused_mtp_errors'],
        'nonfinite_events': out['engine_logs']['nonfinite_events'],
        'gpu_free_min_mib': out['memory']['gpu_free_min_mib'],
        'ram_avail_min_gib': out['memory']['host_available_min_gib'],
        'proc_vmswap_max_bytes': out['memory']['proc_vmswap_max_bytes'],
        'sys_swap_delta_max_bytes': out['memory']['sys_swap_delta_max_bytes'],
        'swap_max_bytes': out['memory']['swap_max_bytes'],
        'floors_ok': (
            out['memory']['samples'] > 0
            and out['memory']['gpu_free_min_mib'] >= VRAM_FLOOR_MIB
            and out['memory']['host_available_min_gib'] >= RAM_FLOOR_GIB
            and out['memory']['proc_vmswap_max_bytes'] == 0
        ),
    }
    print(f"EXP1_2X128K [{label}]:", json.dumps(out['summary']), flush=True)
    assert_no_hard_failure(label, cand, out['engine_logs'], out['scored_coding']['all_correct'], scored_str)
    return out


# ---------------------------------------------------------------------------
# Experiment 2 & 2b: 4x128K A/B/A arm scorer + Full Qualification scorer
# ---------------------------------------------------------------------------
def score_4x128k_arm(
    cand: dict,
    label: str,
    api_key: str,
    work_dir: Path,
    *,
    full_qualification: bool = False,
) -> dict:
    run_dir = work_dir / f"{label}_{cand['name']}_{time.monotonic_ns()}"
    model = cand['model_name']
    set_gpu_state('switching', active_arm=cand['name'], current_run_id=run_dir.name)
    out = {
        'label': label,
        'full_qualification': full_qualification,
        'candidate': cand['name'],
        'strata_exe': cand['strata_exe'],
        'parallel': cand['parallel'],
        'max_context': cand['max_context'],
        'kv': cand['kv'],
        'kv_resident': cand['kv_resident'],
        'vram_reserve_mib': cand['vram_reserve_mib'],
        'extra_env': cand['extra_env'],
        'parallel_4x_code_bursts': [],
    }
    with FusedStrataServer(cand, api_key, run_dir) as srv:
        out['load_s'] = srv.load_s
        out['slots'] = srv.slots
        set_gpu_state('scoring', active_arm=cand['name'], current_run_id=run_dir.name)
        with opt.TelemetrySampler(watched_pid=srv.proc.pid if srv.proc else None) as mon:
            # 0. Warmup all 4 slots simultaneously
            bar = threading.Barrier(4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        opt.sse_chat_direct, api_key, model,
                        [panel.message('user', f'Warmup slot {i}: reply ok.')],
                        max_tokens=16, barrier=bar,
                    )
                    for i in range(4)
                ]
                for f in futs:
                    f.result()

            # 1. Two 4-simultaneous overlapping coding streams (320 tokens each)
            coding_bursts = [
                (
                    'burst_1',
                    [
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 thread-safe LRU cache with TTL expiration using a doubly linked list. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 binary min-heap priority queue supporting push, pop, peek, and decrease-key. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 token-bucket rate limiter class supporting burst capacity, async wait, and per-key buckets. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 trie (prefix tree) supporting insert, search, starts_with, delete, and autocomplete top-k. Output code only.',
                    ],
                ),
                (
                    'burst_2',
                    [
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 disjoint-set union (union-find) with path compression, union by rank, and rollback support. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 ring buffer (circular queue) with thread-safe blocking put/get and overflow metrics. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 consistent hashing ring with virtual nodes, node addition/removal, and key lookup. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 async task scheduler supporting cron-like intervals, jitter, retries, and graceful shutdown. Output code only.',
                    ],
                ),
            ]
            for bname, prompts in coding_bursts:
                bar = threading.Barrier(4)
                t0 = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [
                        ex.submit(
                            opt.sse_chat_direct, api_key, model,
                            [panel.message('user', p)],
                            max_tokens=320, barrier=bar,
                        )
                        for p in prompts
                    ]
                    res_list = [f.result() for f in futs]
                ov = opt.compute_overlap_metrics(res_list, t0)
                out['parallel_4x_code_bursts'].append({'burst': bname, **ov})

            # 2. Solo 1-agent decode check
            r_solo_code = opt.sse_chat_direct(
                api_key, model,
                [panel.message('user', f'Run {secrets.token_hex(3)}. Write a clean Python 3 balanced AVL tree implementation with insert and in-order traversal. Output code only.')],
                max_tokens=320,
            )
            r_solo_prose = opt.sse_chat_direct(
                api_key, model,
                [panel.message('user', f'Run {secrets.token_hex(3)}. Explain how MVCC snapshot isolation works in PostgreSQL in about 220 words of clear technical prose.')],
                max_tokens=320,
            )
            out['solo'] = {
                'code_decode_tps': r_solo_code['wall_decode_tps'],
                'prose_decode_tps': r_solo_prose['wall_decode_tps'],
                'code_ttft_s': r_solo_code['ttft_s'],
                'prose_ttft_s': r_solo_prose['ttft_s'],
            }

            # 3. Four simultaneous scored coding tasks (panel.TASKS[0..3], 152/152 cases)
            bar = threading.Barrier(4)
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        opt.sse_chat_direct, api_key, model,
                        [panel.message('user', panel.LANG + task[2])],
                        max_tokens=384, barrier=bar,
                    )
                    for task in panel.TASKS[:4]
                ]
                scored_res = [f.result() for f in futs]
            scored_ov = opt.compute_overlap_metrics(scored_res, t0)
            scored_details = []
            passed_cases = total_cases = 0
            all_tasks_ok = True
            for task, r in zip(panel.TASKS[:4], scored_res):
                ok, meta = panel.code_score(r['content'], task)
                all_tasks_ok = all_tasks_ok and ok
                passed_cases += meta.get('passed', 0)
                total_cases += meta['case_count']
                scored_details.append({
                    'task': task[0], 'ok': ok, **meta,
                    'ttft_s': r['ttft_s'], 'per_agent_tps': r['wall_decode_tps'],
                })
            out['scored_4x_coding'] = {
                'passed_cases': passed_cases,
                'total_cases': total_cases,
                'all_correct': all_tasks_ok and passed_cases == total_cases,
                'overlap': scored_ov,
                'tasks': scored_details,
            }

            # Optional full qualification checks (4x8K prefill, 4x shared-4K prefix, 65K & 128K needles)
            if full_qualification:
                # 4a. Four simultaneous overlapping 8K prefills
                needles_8k = [secrets.token_hex(7) for _ in range(4)]
                prompts_8k = [opt.make_filler_prompt(nd, 8192) for nd in needles_8k]
                bar = threading.Barrier(4)
                t0 = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [
                        ex.submit(
                            opt.sse_chat_direct, api_key, model,
                            [panel.message('user', p)],
                            max_tokens=32, timeout=240, barrier=bar,
                        )
                        for p in prompts_8k
                    ]
                    res_8k = [f.result() for f in futs]
                wall_8k = round(time.monotonic() - t0, 3)
                got_8k = [r['content'].strip().strip('`').strip() for r in res_8k]
                ok_8k = [g == exp for g, exp in zip(got_8k, needles_8k)]
                total_ptoks_8k = sum(r['prompt_tokens'] for r in res_8k)
                max_ttft_8k = max(r['ttft_s'] for r in res_8k)
                out['parallel_4x_8k_prefill'] = {
                    'wall_all_s': wall_8k,
                    'prompt_tokens': [r['prompt_tokens'] for r in res_8k],
                    'ttfts_s': [r['ttft_s'] for r in res_8k],
                    'max_ttft_s': round(max_ttft_8k, 4),
                    'agg_prefill_tps': round(total_ptoks_8k / max(max_ttft_8k, 1e-6), 2),
                    'wall_prefill_tps': round(total_ptoks_8k / max(wall_8k, 1e-6), 2),
                    'needles_ok': ok_8k,
                    'all_needles_ok': all(ok_8k),
                }

                # 4b. Prefix retention across 4 agents sharing a ~4K coding system prompt
                sys_prompt = opt.make_shared_coding_system_prompt(4096)
                agent_tags = [f'AGENT-{i}-{secrets.token_hex(3)}' for i in range(4)]
                t1_msgs = [
                    [
                        panel.message('system', sys_prompt),
                        panel.message('user', f'You are {tag}. Acknowledge your agent ID in one short sentence.'),
                    ]
                    for tag in agent_tags
                ]
                bar = threading.Barrier(4)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [
                        ex.submit(
                            opt.sse_chat_direct, api_key, model, msgs,
                            max_tokens=32, extra={'cache_prompt': True}, barrier=bar,
                        )
                        for msgs in t1_msgs
                    ]
                    t1_res = [f.result() for f in futs]

                t2_msgs = [
                    t1_msgs[i] + [
                        panel.message('assistant', t1_res[i]['content']),
                        panel.message('user', f'Repeat only your exact agent ID {agent_tags[i]}.'),
                    ]
                    for i in range(4)
                ]
                bar = threading.Barrier(4)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [
                        ex.submit(
                            opt.sse_chat_direct, api_key, model, msgs,
                            max_tokens=32, extra={'cache_prompt': True}, barrier=bar,
                        )
                        for msgs in t2_msgs
                    ]
                    t2_res = [f.result() for f in futs]

                t2_cached = [r['cached_tokens'] for r in t2_res]
                t1_ttfts = [r['ttft_s'] for r in t1_res]
                t2_ttfts = [r['ttft_s'] for r in t2_res]
                out['prefix_retention_4x'] = {
                    'turn1_prompt_tokens': [r['prompt_tokens'] for r in t1_res],
                    'turn1_ttfts_s': t1_ttfts,
                    'turn2_prompt_tokens': [r['prompt_tokens'] for r in t2_res],
                    'turn2_cached_tokens': t2_cached,
                    'turn2_ttfts_s': t2_ttfts,
                    'slots_hitting_cache': sum(1 for c in t2_cached if c >= 3000),
                    'retained_ok': (
                        sum(1 for c in t2_cached if c >= 3000) == 4
                        and statistics.median(t2_ttfts) < statistics.median(t1_ttfts) * 0.7
                    ),
                }

                # 4c. 65K & 128K exact-key needles
                out['needles'] = opt.run_long_needles_direct(api_key, model, [65536, 128000])

        out['memory'] = mon.summary()

    out['engine_logs'] = parse_fused_strata_logs(run_dir / 'engine.log', run_dir / 'server.log')
    agg_4x = statistics.mean(b['agg_decode_tps'] for b in out['parallel_4x_code_bursts'])
    wall_agg_4x = statistics.mean(b['wall_agg_tps'] for b in out['parallel_4x_code_bursts'])
    per_agent_4x = statistics.median(
        r for b in out['parallel_4x_code_bursts'] for r in b['per_agent_tps']
    )
    overlap_4x = statistics.mean(b['all_n_overlap_ratio'] for b in out['parallel_4x_code_bursts'])
    concurrency_4x = statistics.mean(b['mean_active_concurrency'] for b in out['parallel_4x_code_bursts'])
    true_par_ok = all(b['true_parallel_ok'] for b in out['parallel_4x_code_bursts'])
    scored_str = f"{out['scored_4x_coding']['passed_cases']}/{out['scored_4x_coding']['total_cases']}"

    summary = {
        'agg_4x_decode_tps': round(agg_4x, 2),
        'wall_4x_agg_tps': round(wall_agg_4x, 2),
        'per_agent_4x_median_tps': round(per_agent_4x, 2),
        'overlap_4x_ratio': round(overlap_4x, 4),
        'mean_active_concurrency': round(concurrency_4x, 3),
        'true_parallel_ok': true_par_ok,
        'solo_code_tps': out['solo']['code_decode_tps'],
        'solo_prose_tps': out['solo']['prose_decode_tps'],
        'scored_4x_cases': scored_str,
        'scored_4x_ok': out['scored_4x_coding']['all_correct'],
        'resident_experts': out['engine_logs']['resident_experts'],
        'resident_pct': out['engine_logs']['resident_pct'],
        'fused_mtp_active': out['engine_logs']['fused_mtp_active'],
        'fused_mtp_chunk_cap': out['engine_logs']['fused_mtp_chunk_cap'],
        'fused_mtp_staging_mib': out['engine_logs']['fused_mtp_staging_mib'],
        'fused_mtp_attn_slots': out['engine_logs']['fused_mtp_attn_slots'],
        'fused_mtp_errors': out['engine_logs']['fused_mtp_errors'],
        'nonfinite_events': out['engine_logs']['nonfinite_events'],
        'gpu_free_min_mib': out['memory']['gpu_free_min_mib'],
        'ram_avail_min_gib': out['memory']['host_available_min_gib'],
        'proc_vmswap_max_bytes': out['memory']['proc_vmswap_max_bytes'],
        'sys_swap_delta_max_bytes': out['memory']['sys_swap_delta_max_bytes'],
        'swap_max_bytes': out['memory']['swap_max_bytes'],
        'floors_ok': (
            out['memory']['samples'] > 0
            and out['memory']['gpu_free_min_mib'] >= VRAM_FLOOR_MIB
            and out['memory']['host_available_min_gib'] >= RAM_FLOOR_GIB
            and out['memory']['proc_vmswap_max_bytes'] == 0
        ),
    }
    if full_qualification:
        needles_ok = all(r['exact_ok'] and r['gpu_free_mib'] >= VRAM_FLOOR_MIB for r in out['needles'])
        summary.update({
            'prefill_4x8k_wall_s': out['parallel_4x_8k_prefill']['wall_all_s'],
            'prefill_4x8k_max_ttft_s': out['parallel_4x_8k_prefill']['max_ttft_s'],
            'prefill_4x8k_agg_tps': out['parallel_4x_8k_prefill']['agg_prefill_tps'],
            'prefill_4x8k_needles_ok': out['parallel_4x_8k_prefill']['all_needles_ok'],
            'prefix_4x_slots_hit': out['prefix_retention_4x']['slots_hitting_cache'],
            'prefix_4x_retained_ok': out['prefix_retention_4x']['retained_ok'],
            'long_needles_ok': needles_ok,
            'needles_exact_ok': all(r['exact_ok'] for r in out['needles']),
            'qualified': (
                summary['floors_ok']
                and true_par_ok
                and out['scored_4x_coding']['all_correct']
                and out['parallel_4x_8k_prefill']['all_needles_ok']
                and out['prefix_retention_4x']['retained_ok']
                and needles_ok
                and out['engine_logs']['nonfinite_events'] == 0
                and out['engine_logs']['fused_mtp_errors'] == 0
            ),
        })
    out['summary'] = summary
    tag = 'EXP2_4X128K_QUAL' if full_qualification else 'EXP2_4X128K'
    print(f"{tag} [{label}]:", json.dumps(out['summary']), flush=True)
    assert_no_hard_failure(label, cand, out['engine_logs'], out['scored_4x_coding']['all_correct'], scored_str)
    if full_qualification and not all(r['exact_ok'] for r in out['needles']):
        raise StopCampaignError(f"[{label}] long-context needle mismatch: {out['needles']}")
    return out


def compute_aba_verdict(
    lever: str,
    metric: str,
    a1: dict,
    b: dict,
    a2: dict,
    *,
    min_gain_floor: float = 0.015,
) -> dict:
    a1_v = float(a1['summary'][metric])
    b_v = float(b['summary'][metric])
    a2_v = float(a2['summary'][metric])
    ctrl_mean = 0.5 * (a1_v + a2_v)
    worst_ctrl = max(a1_v, a2_v)
    noise = abs(a1_v - a2_v) / max(min(a1_v, a2_v), 1e-6)
    worst_gain = (b_v - worst_ctrl) / max(worst_ctrl, 1e-6)
    mean_gain = (b_v - ctrl_mean) / max(ctrl_mean, 1e-6)
    beats_both = b_v > worst_ctrl

    solo_ctrl = min(a1['summary']['solo_code_tps'], a2['summary']['solo_code_tps'])
    solo_gain = (b['summary']['solo_code_tps'] - solo_ctrl) / max(solo_ctrl, 1e-6)

    scored_ok = b['summary'].get('scored_coding_ok', b['summary'].get('scored_4x_ok', False))
    valid = (
        b['summary']['floors_ok']
        and scored_ok
        and b['summary']['fused_mtp_active']
        and b['summary']['fused_mtp_errors'] == 0
        and b['summary']['nonfinite_events'] == 0
    )
    passed = valid and beats_both and (worst_gain > max(noise, min_gain_floor)) and (solo_gain >= -0.05)
    verdict = {
        'lever': lever,
        'metric': metric,
        'passed': passed,
        'valid': valid,
        'beats_both': beats_both,
        'A1_val': a1_v,
        'B_val': b_v,
        'A2_val': a2_v,
        'ctrl_mean': round(ctrl_mean, 2),
        'noise': round(noise, 4),
        'worst_gain': round(worst_gain, 4),
        'mean_gain': round(mean_gain, 4),
        'solo_gain': round(solo_gain, 4),
        'b_gpu_free_min_mib': b['summary']['gpu_free_min_mib'],
        'b_resident_experts': b['summary']['resident_experts'],
        'b_resident_pct': b['summary']['resident_pct'],
        'b_fused_mtp_active': b['summary']['fused_mtp_active'],
        'b_fused_mtp_attn_slots': b['summary']['fused_mtp_attn_slots'],
        'b_fused_mtp_staging_mib': b['summary']['fused_mtp_staging_mib'],
        'A1': a1,
        'B': b,
        'A2': a2,
    }
    print(
        f"ABA_VERDICT [{lever}]: passed={passed} valid={valid} beats_both={beats_both} "
        f"{metric}: A1={a1_v} B={b_v} A2={a2_v} worst_gain={worst_gain:+.2%} mean_gain={mean_gain:+.2%} "
        f"noise={noise:.2%} vram_free={b['summary']['gpu_free_min_mib']}MiB "
        f"res_exp={b['summary']['resident_experts']} ({b['summary']['resident_pct']}%) "
        f"attn_slots={b['summary']['fused_mtp_attn_slots']}",
        flush=True,
    )
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description='Sybil A/B/A benchmark for patched STRATA_BATCH_MTP_FUSED=1')
    parser.add_argument(
        '--strata-bin',
        type=Path,
        default=FUSED_STRATA_EXE,
        help='Path to patched strata binary',
    )
    parser.add_argument('--dry-run', action='store_true', help='Validate paths without touching GPU')
    args = parser.parse_args()

    strata_exe = args.strata_bin.resolve()
    if strata_exe == SEALED_STRATA_EXE.resolve():
        raise ValueError(f'Refusing to run against sealed binary {SEALED_STRATA_EXE}')

    missing = validate_fused_runtime(strata_exe)
    if args.dry_run:
        print(json.dumps({
            'dry_run': True,
            'strata_exe': str(strata_exe),
            'receipt': str(RECEIPT),
            'missing': missing,
            'ok': len(missing) == 0,
        }, indent=2))
        return 1 if missing else 0

    if missing:
        raise FileNotFoundError(f'Runtime preflight failed: {missing}')

    os.umask(0o077)
    api_key = opt.load_api_key()
    started = time.time()
    work_dir = HERE / f'strata-fused-mtp-aba-{time.time_ns()}'
    work_dir.mkdir(mode=0o700, parents=True)

    receipt: dict = {
        'status': 'running',
        'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'strata_exe': str(strata_exe),
        'work_dir': str(work_dir),
        'exp1_2x128k_aba': None,
        'exp2_4x128k_aba': None,
        'exp2_vram_reserve_probes': [],
        'exp2b_attn_slots': None,
        'exp2_winner_config': None,
        'exp2_winner_qualification': None,
        'restore_fallback_s': None,
    }
    set_worker('strata-fused-mtp-aba', status='running', pid=os.getpid(), receipt=str(RECEIPT))
    opt.write_receipt_atomic(RECEIPT, receipt)

    opt.CAMPAIGN_LOCK.parent.mkdir(parents=True, exist_ok=True)
    require_shared_data_root()
    with opt.CAMPAIGN_LOCK.open('a+b') as camp_fh:
        fcntl.flock(camp_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        switch_fh = None
        try:
            switch_fh = opt.SWITCH_LOCK.open('a+b')
            fcntl.flock(switch_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            set_gpu_state('switching', active_arm='strata-fused-mtp-aba', current_run_id=work_dir.name)
            opt.stop_picker_local()

            # ---------------------------------------------------------------
            # Experiment 1: 2x128K (kvr16384, vr2048) A/B/A for FUSED=1
            # ---------------------------------------------------------------
            print('\n=== EXPERIMENT 1: 2x128K (kvr16384, vr2048) STRATA_BATCH_MTP_FUSED A/B/A ===', flush=True)
            exp1_ctrl = build_fused_candidate(
                '2x128k_kvr16384_vr2048_fused0',
                strata_exe=strata_exe,
                parallel=2,
                max_context=131072,
                kv='k8v4',
                vram_reserve_mib=2048,
                kv_resident=16384,
                extra_env={'STRATA_BATCH_MTP_FUSED': '0'},
                model_name='qwen4-strata-2x128k',
            )
            exp1_test = build_fused_candidate(
                '2x128k_kvr16384_vr2048_fused1',
                strata_exe=strata_exe,
                parallel=2,
                max_context=131072,
                kv='k8v4',
                vram_reserve_mib=2048,
                kv_resident=16384,
                extra_env={'STRATA_BATCH_MTP_FUSED': '1'},
                model_name='qwen4-strata-2x128k',
            )
            e1_a1 = score_2x128k_arm(exp1_ctrl, 'exp1_A1', api_key, work_dir)
            receipt['exp1_2x128k_aba'] = {'A1': e1_a1}
            opt.write_receipt_atomic(RECEIPT, receipt)

            e1_b = score_2x128k_arm(exp1_test, 'exp1_B', api_key, work_dir)
            receipt['exp1_2x128k_aba'] = {'A1': e1_a1, 'B': e1_b}
            opt.write_receipt_atomic(RECEIPT, receipt)

            e1_a2 = score_2x128k_arm(exp1_ctrl, 'exp1_A2', api_key, work_dir)
            e1_verdict = compute_aba_verdict(
                'EXP1_2x128K_STRATA_BATCH_MTP_FUSED',
                'concurrent_agg_decode_tps',
                e1_a1, e1_b, e1_a2,
            )
            receipt['exp1_2x128k_aba'] = e1_verdict
            opt.write_receipt_atomic(RECEIPT, receipt)

            # ---------------------------------------------------------------
            # Experiment 2: 4x128K (kvr16384, vr2200 -> 2304 if A1 < 1536 MiB) A/B/A
            # ---------------------------------------------------------------
            print('\n=== EXPERIMENT 2: 4x128K (kvr16384) STRATA_BATCH_MTP_FUSED A/B/A ===', flush=True)
            vr_4x = 2200
            exp2_ctrl = build_fused_candidate(
                f'4x128k_kvr16384_vr{vr_4x}_fused0',
                strata_exe=strata_exe,
                parallel=4,
                max_context=131072,
                kv='k8v4',
                vram_reserve_mib=vr_4x,
                kv_resident=16384,
                extra_env={'STRATA_BATCH_MTP_FUSED': '0'},
                model_name='qwen4-strata-4x128k',
            )
            e2_a1 = score_4x128k_arm(exp2_ctrl, f'exp2_A1_vr{vr_4x}', api_key, work_dir)
            receipt['exp2_vram_reserve_probes'].append({
                'vram_reserve_mib': vr_4x,
                'gpu_free_min_mib': e2_a1['summary']['gpu_free_min_mib'],
                'resident_experts': e2_a1['summary']['resident_experts'],
                'floors_ok': e2_a1['summary']['floors_ok'],
            })
            if e2_a1['summary']['gpu_free_min_mib'] < VRAM_FLOOR_MIB:
                print(
                    f"EXP2 A1 at vr={vr_4x} had gpu_free_min_mib={e2_a1['summary']['gpu_free_min_mib']} "
                    f"< {VRAM_FLOOR_MIB}; bumping to vr=2304 and re-running A1!",
                    flush=True,
                )
                vr_4x = 2304
                exp2_ctrl = build_fused_candidate(
                    f'4x128k_kvr16384_vr{vr_4x}_fused0',
                    strata_exe=strata_exe,
                    parallel=4,
                    max_context=131072,
                    kv='k8v4',
                    vram_reserve_mib=vr_4x,
                    kv_resident=16384,
                    extra_env={'STRATA_BATCH_MTP_FUSED': '0'},
                    model_name='qwen4-strata-4x128k',
                )
                e2_a1 = score_4x128k_arm(exp2_ctrl, f'exp2_A1_vr{vr_4x}', api_key, work_dir)
                receipt['exp2_vram_reserve_probes'].append({
                    'vram_reserve_mib': vr_4x,
                    'gpu_free_min_mib': e2_a1['summary']['gpu_free_min_mib'],
                    'resident_experts': e2_a1['summary']['resident_experts'],
                    'floors_ok': e2_a1['summary']['floors_ok'],
                })

            exp2_test = build_fused_candidate(
                f'4x128k_kvr16384_vr{vr_4x}_fused1',
                strata_exe=strata_exe,
                parallel=4,
                max_context=131072,
                kv='k8v4',
                vram_reserve_mib=vr_4x,
                kv_resident=16384,
                extra_env={'STRATA_BATCH_MTP_FUSED': '1'},
                model_name='qwen4-strata-4x128k',
            )
            receipt['exp2_4x128k_aba'] = {'vram_reserve_mib': vr_4x, 'A1': e2_a1}
            opt.write_receipt_atomic(RECEIPT, receipt)

            e2_b = score_4x128k_arm(exp2_test, f'exp2_B_vr{vr_4x}', api_key, work_dir)
            receipt['exp2_4x128k_aba'] = {'vram_reserve_mib': vr_4x, 'A1': e2_a1, 'B': e2_b}
            opt.write_receipt_atomic(RECEIPT, receipt)

            e2_a2 = score_4x128k_arm(exp2_ctrl, f'exp2_A2_vr{vr_4x}', api_key, work_dir)
            e2_verdict = compute_aba_verdict(
                f'EXP2_4x128K_vr{vr_4x}_STRATA_BATCH_MTP_FUSED',
                'agg_4x_decode_tps',
                e2_a1, e2_b, e2_a2,
            )
            e2_verdict['vram_reserve_mib'] = vr_4x
            receipt['exp2_4x128k_aba'] = e2_verdict
            opt.write_receipt_atomic(RECEIPT, receipt)

            # Determine 4x128K winner & optionally run Experiment 2b (STRATA_BATCH_MTP_ATTN_SLOTS)
            winning_4x_cand = exp2_ctrl
            winning_4x_tps = e2_verdict['ctrl_mean']

            # If B beat A1 & A2 cleanly on speed + accuracy, check if B dipped slightly below 1536 MiB solely from staging
            if e2_verdict['beats_both'] and e2_verdict['worst_gain'] > max(e2_verdict['noise'], 0.015) and e2_b['summary']['scored_4x_ok']:
                if not e2_b['summary']['floors_ok'] and vr_4x < 2304:
                    print(
                        f"EXP2 B beat A1 & A2 (+{e2_verdict['worst_gain']:.2%}) but gpu_free_min_mib="
                        f"{e2_b['summary']['gpu_free_min_mib']} < {VRAM_FLOOR_MIB} due to fused staging; "
                        f"re-testing B at vr=2304!",
                        flush=True,
                    )
                    vr_4x = 2304
                    exp2_test_vr2304 = build_fused_candidate(
                        f'4x128k_kvr16384_vr{vr_4x}_fused1',
                        strata_exe=strata_exe,
                        parallel=4,
                        max_context=131072,
                        kv='k8v4',
                        vram_reserve_mib=vr_4x,
                        kv_resident=16384,
                        extra_env={'STRATA_BATCH_MTP_FUSED': '1'},
                        model_name='qwen4-strata-4x128k',
                    )
                    e2_b_vr2304 = score_4x128k_arm(exp2_test_vr2304, 'exp2_B_vr2304', api_key, work_dir)
                    receipt['exp2_vram_reserve_probes'].append({
                        'vram_reserve_mib': vr_4x,
                        'fused': 1,
                        'gpu_free_min_mib': e2_b_vr2304['summary']['gpu_free_min_mib'],
                        'agg_4x_decode_tps': e2_b_vr2304['summary']['agg_4x_decode_tps'],
                        'floors_ok': e2_b_vr2304['summary']['floors_ok'],
                    })
                    if e2_b_vr2304['summary']['floors_ok'] and e2_b_vr2304['summary']['agg_4x_decode_tps'] > max(e2_verdict['A1_val'], e2_verdict['A2_val']):
                        exp2_test = exp2_test_vr2304
                        e2_b = e2_b_vr2304
                        e2_verdict['b_vr2304_recovery'] = e2_b_vr2304
                        e2_verdict['passed'] = True
                        receipt['exp2_4x128k_aba'] = e2_verdict
                        opt.write_receipt_atomic(RECEIPT, receipt)

            if e2_verdict['passed']:
                winning_4x_cand = copy.deepcopy(exp2_test)
                winning_4x_tps = e2_b['summary']['agg_4x_decode_tps']

                # Experiment 2b: STRATA_BATCH_MTP_ATTN_SLOTS=1 on top of B
                print('\n=== EXPERIMENT 2b: 4x128K STRATA_BATCH_MTP_ATTN_SLOTS=1 A/B ===', flush=True)
                exp2b_cand = build_fused_candidate(
                    f'4x128k_kvr16384_vr{vr_4x}_fused1_attnslots1',
                    strata_exe=strata_exe,
                    parallel=4,
                    max_context=131072,
                    kv='k8v4',
                    vram_reserve_mib=vr_4x,
                    kv_resident=16384,
                    extra_env={'STRATA_BATCH_MTP_FUSED': '1', 'STRATA_BATCH_MTP_ATTN_SLOTS': '1'},
                    model_name='qwen4-strata-4x128k',
                )
                e2b_on = score_4x128k_arm(exp2b_cand, f'exp2b_attnslots1_vr{vr_4x}', api_key, work_dir)
                b_default_mode = e2_b['summary']['fused_mtp_attn_slots']
                exp2b_doc = {
                    'baseline_B_attn_slots_mode': b_default_mode,
                    'baseline_B_agg_4x_tps': e2_b['summary']['agg_4x_decode_tps'],
                    'attn_slots_1': e2b_on,
                    'gain_vs_B': round(
                        (e2b_on['summary']['agg_4x_decode_tps'] - e2_b['summary']['agg_4x_decode_tps'])
                        / max(e2_b['summary']['agg_4x_decode_tps'], 1e-6),
                        4,
                    ),
                }
                # If B already auto-enabled attn_slots=on, also probe attn_slots=0 so we have an exact 0 vs 1 A/B!
                if b_default_mode == 'on':
                    print('Note: B auto-enabled attn_slots=on; running attn_slots=0 probe for exact 0 vs 1 A/B.', flush=True)
                    exp2b_off_cand = build_fused_candidate(
                        f'4x128k_kvr16384_vr{vr_4x}_fused1_attnslots0',
                        strata_exe=strata_exe,
                        parallel=4,
                        max_context=131072,
                        kv='k8v4',
                        vram_reserve_mib=vr_4x,
                        kv_resident=16384,
                        extra_env={'STRATA_BATCH_MTP_FUSED': '1', 'STRATA_BATCH_MTP_ATTN_SLOTS': '0'},
                        model_name='qwen4-strata-4x128k',
                    )
                    e2b_off = score_4x128k_arm(exp2b_off_cand, f'exp2b_attnslots0_vr{vr_4x}', api_key, work_dir)
                    exp2b_doc['attn_slots_0'] = e2b_off
                    exp2b_doc['gain_1_vs_0'] = round(
                        (e2b_on['summary']['agg_4x_decode_tps'] - e2b_off['summary']['agg_4x_decode_tps'])
                        / max(e2b_off['summary']['agg_4x_decode_tps'], 1e-6),
                        4,
                    )
                    # Check if attn_slots=0 is actually faster AND valid
                    if (
                        e2b_off['summary']['floors_ok']
                        and e2b_off['summary']['scored_4x_ok']
                        and e2b_off['summary']['agg_4x_decode_tps'] > max(winning_4x_tps, e2b_on['summary']['agg_4x_decode_tps']) * 1.01
                    ):
                        winning_4x_cand = copy.deepcopy(exp2b_off_cand)
                        winning_4x_tps = e2b_off['summary']['agg_4x_decode_tps']
                        exp2b_doc['selected'] = 'attn_slots_0'
                    elif (
                        e2b_on['summary']['floors_ok']
                        and e2b_on['summary']['scored_4x_ok']
                        and e2b_on['summary']['agg_4x_decode_tps'] > winning_4x_tps * 1.01
                    ):
                        winning_4x_cand = copy.deepcopy(exp2b_cand)
                        winning_4x_tps = e2b_on['summary']['agg_4x_decode_tps']
                        exp2b_doc['selected'] = 'attn_slots_1'
                    else:
                        exp2b_doc['selected'] = 'baseline_B_auto'
                else:
                    if (
                        e2b_on['summary']['floors_ok']
                        and e2b_on['summary']['scored_4x_ok']
                        and e2b_on['summary']['agg_4x_decode_tps'] > winning_4x_tps * 1.01
                    ):
                        winning_4x_cand = copy.deepcopy(exp2b_cand)
                        winning_4x_tps = e2b_on['summary']['agg_4x_decode_tps']
                        exp2b_doc['selected'] = 'attn_slots_1'
                    else:
                        exp2b_doc['selected'] = 'baseline_B'
                receipt['exp2b_attn_slots'] = exp2b_doc
                opt.write_receipt_atomic(RECEIPT, receipt)

            # ---------------------------------------------------------------
            # Full Qualification on the winning 4x128K configuration
            # ---------------------------------------------------------------
            print(f"\n=== FULL QUALIFICATION ON WINNING 4x128K CONFIG: {winning_4x_cand['name']} ===", flush=True)
            receipt['exp2_winner_config'] = winning_4x_cand
            qual = score_4x128k_arm(
                winning_4x_cand,
                f"qual_{winning_4x_cand['name']}",
                api_key,
                work_dir,
                full_qualification=True,
            )
            receipt['exp2_winner_qualification'] = qual
            receipt['status'] = 'completed'
        except BaseException as exc:
            receipt['status'] = 'stopped_on_error' if isinstance(exc, StopCampaignError) else 'failed'
            receipt['error'] = repr(exc)
            print(f'CAMPAIGN STOPPED: {exc}', file=sys.stderr, flush=True)
            raise
        finally:
            if switch_fh is not None:
                try:
                    fcntl.flock(switch_fh, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    switch_fh.close()
                except OSError:
                    pass
                switch_fh = None

            try:
                set_gpu_state('switching', active_arm=opt.FALLBACK_ARM, current_run_id=work_dir.name + '-restore')
                receipt['restore_fallback_s'] = opt.restore_fallback_qwen4(work_dir)
                set_gpu_state('idle', active_arm=opt.FALLBACK_ARM)
            except Exception as restore_exc:
                receipt['restore_error'] = repr(restore_exc)
                set_gpu_state('error', active_arm=opt.FALLBACK_ARM, current_run_id=work_dir.name + '-restore-failed')

            receipt['elapsed_s'] = round(time.time() - started, 2)
            receipt['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
            opt.write_receipt_atomic(RECEIPT, receipt)
            set_worker(
                'strata-fused-mtp-aba',
                status=receipt['status'],
                receipt=str(RECEIPT),
                winner_4x=(receipt.get('exp2_winner_config') or {}).get('name'),
            )
            print('\nSTRATA_FUSED_MTP_ABA_DONE ' + str(RECEIPT), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
