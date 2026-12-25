#!/usr/bin/env python3
"""Sybil inference-optimisation-skill Phase 2 optimization campaign for qwen4-strata-4x128k on infer.

Baseline C0 (sealed production preset `qwen4-strata-4x128k`):
  mtp1-sp4-mq4all-bmtp1-kvk8v4-kvr16384-vr2200-pw13-pleram
  Binary: $INFER_DATA_DIR/qwen4-trial/strata/build/helpfix/strata

Tests ONLY levers verified safe & active by the Step 1 code audit, in clean single-lever A/B/A order:
  - Lever R1 (RAM Conversation Parking Capacity & Floor):
      C0 vs C0 + (--conversation-cache-slots 8 --conversation-cache-mib 12288 --conversation-cache-min-free-mib 8192)
      A/B/A on 6-agent x 2-turn (~6.3K unique tokens each) oversubscription + 4-stream decode guardrail.
      Note: server.py already auto-sets --conversation-cache-mib 13568 on infer, but engine default
      --conversation-cache-slots 4 caused 2/6 FIFO evictions on Turn 2. Raising slots -> 8 with an explicit
      12288 MiB cap + 8192 MiB RAM floor also enables server.py's --conversation-cache-min-tokens 1024.
  - Lever R2 (Shared System-Prompt Root Cache via `strata_prefix`):
      A/B/A on C0: request-level `strata_prefix: {"messages": 1}` (off vs on vs off) on
      1 warm agent + 4 cold sibling subagents sharing a 4.1K coding system prompt.
      Note: Qwen4's chat_template.jinja prepends a ~11-token synthetic reasoning-effort system turn before
      the user's system prompt, causing generate.cpp:21622-21627 (--prompt-cache-root 2048) to break on
      the first <|im_start|> (i ~ 11 < 2048) and leave root_at = -1. `strata_prefix: {"messages": 1}`
      resolves the exact pin=N boundary across all 4 slots on the sealed binary.
  - Lever V1a (`--vram-reserve-mib 2304`, `--kv k8v4`):
      A/B/A on 4x24K simultaneous long-context stress (4/4 dual-fact retrieval + >= 1,536 MiB free VRAM),
      4-stream parallel decode, solo decode, 152/152 simultaneous coding, 65K & 128K needles, resident experts.
  - Lever V1b (`--kv q4_0 --kv-resident 16384 --vram-reserve-mib 2200`, auto-stepping to `2304` if 4x24K
      min free VRAM < 1,536 MiB):
      Same full A/B/A qualification & 4x24K stress suite vs C0.

Holds both campaign & switch locks, stops picker-local.service while testing candidates directly on :8080,
writes incremental & final JSON receipts to workers/strata-4x128k-opt2.json (zero secrets), and ALWAYS
restores qwen4-35b-a3b (e4-t13-u256) in a finally block.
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
import sys
import tempfile
import threading
import time
from pathlib import Path
from gpu_data_root import require_shared_data_root
from typing import Any

HERE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
SCRIPTS = Path.home() / 'dev/infer-server/scripts'
sys.path[:0] = [str(HERE / 'stage-v2'), str(SCRIPTS), str(HERE)]

import panel  # noqa: E402
import run_prompt_experiments as pexp  # noqa: E402
import run_strata_parallel_opt as opt  # noqa: E402
from coord import set_gpu_state, set_worker  # noqa: E402

CAMPAIGN_LOCK = opt.CAMPAIGN_LOCK
SWITCH_LOCK = opt.SWITCH_LOCK
SWITCH_SCRIPT = opt.SWITCH_SCRIPT
RECEIPT = HERE / 'workers/strata-4x128k-opt2.json'
SEALED_STRATA_EXE = opt._QWEN4_STRATA_EXE

VRAM_FLOOR_MIB = opt.VRAM_FLOOR_MIB
RAM_FLOOR_GIB = opt.RAM_FLOOR_GIB
FALLBACK_MODEL = opt.FALLBACK_MODEL
FALLBACK_ARM = opt.FALLBACK_ARM

VALID_LEVERS = ('R1', 'R2', 'V1a', 'V1b')

CODE_AUDIT_FINDINGS: dict[str, Any] = {
    'R1_CONVERSATION_CACHE': {
        'safe_with_parallel4_bmtp_kvr16384': True,
        'engine_defaults': {
            'conversation_cache_mib': -1,  # auto-sized up to 8192 MiB in conversation_memory.hpp:131-139
            'conversation_cache_slots': 4,  # generate.cpp:1095
            'conversation_cache_min_free_mib': 2560,  # generate.cpp:1097
            'conversation_cache_min_tokens': 0,  # generate.cpp:1101
        },
        'server_py_behavior': (
            'terminal/serve/server.py:4014-4047 calls conversation_cache_min_tokens_args() BEFORE '
            'conversation_cache_budget_args() (strata_control/conversation_cache_size.py:86-102). '
            'On infer (61.3 GiB RAM), server.py automatically appends --conversation-cache-mib 13568 '
            'when omitted, leaves --conversation-cache-slots at engine default 4, and skips adding '
            '--conversation-cache-min-tokens 1024 because --conversation-cache-mib was not yet in args.'
        ),
        'root_cause_of_6agent_evictions': (
            'Not budget exhaustion (13,568 MiB was already enabled), but --conversation-cache-slots=4 '
            '(generate.cpp:1095). On every Turn 2 admission, park_current() (generate.cpp:19996) parks '
            'the outgoing main session; with 6 unique agents and only 4 parked slots, make_room() '
            '(conversation_cache.hpp:478) evicts 2 parked conversations FIFO before their Turn 2 arrives.'
        ),
        'compatibility_notes': (
            'Automatic parking via park_current() (generate.cpp:14667) and park_slot() (generate.cpp:17186-17245, '
            'enabled when --batch-mtp is active so each slot owns draft KV). conversation_snapshot.cpp:42,87-121,562-575 '
            'explicitly supports kv_mode==1 (main QSA streamed host pools + kv_stream_reset) and kv_mode==2 '
            '(MTP draft ring in INT8 under k8v4 or Q4_0 under q4_0 + kv_ring_restore).'
        ),
        'footprint_mib_per_parked_conv_k8v4': {
            'fixed_state_per_checkpoint_mib': 63.4,  # empirically verified from engine.log:100,112
            'kv_kib_per_token_k8v4': 9.3,  # 10x816 B/tok QSA + 1x1056 B/tok MTP + ~80 B/tok idx
            'approx_6k3_conv_mib': '184-248 MiB (live + 1-2 checkpoints)',
            'approx_24k_conv_mib': '408 MiB (live + 2 checkpoints)',
            'recommended_test_flags': [
                '--conversation-cache-slots', '8',
                '--conversation-cache-mib', '12288',
                '--conversation-cache-min-free-mib', '8192',
            ],
        },
    },
    'R2_SHARED_PREFIX_ROOT': {
        'safe_with_parallel4_bmtp_kvr16384': True,
        'engine_defaults': {
            'prompt_cache': 6,  # generate.cpp:1093
            'prompt_cache_every': 16384,  # generate.cpp:1129
            'prompt_cache_root': 2048,  # generate.cpp:1134, 4236 (undocumented in --help)
            'turn_token': 248045,  # generate.cpp:1137 (<|im_start|>, matches Qwen4 vocab.json)
        },
        'qwen4_auto_root_bug': (
            'Qwen4 chat_template.jinja:120-187 always prepends a ~11-token synthetic first system turn '
            '("<|im_start|>system\\nReasoning effort is set to <effort>.<|im_end|>\\n") before the user '
            'system message. generate.cpp:21622-21627 loops from i=1 to last_turn looking for turn_token '
            'and immediately `break;`s on the first match (i ~ 11 < 2048 when tools < 2048 tokens), '
            'leaving root_at = -1 so auto system-prompt checkpointing never fires for user system prompts.'
        ),
        'working_mechanism': (
            'Request-body `"strata_prefix": {"messages": 1}` (server.py:6113-6210, 1613-1619, 8754) renders '
            'messages[:1] (both the synthetic reasoning-effort header and the 4.1K user system prompt) and '
            'emits `pin=N` on BGEN. generate.cpp:21647-21657,21747-21757 checkpoints and pins at N; '
            'generate.cpp:23831 retains the pinned checkpoint in main session `checks` on slot admission; '
            'cold siblings arriving on slots 0..3 match `resume == req_pin` (`pin_sibling = true` at '
            'generate.cpp:19823) and skip parking/re-prefill. Works cleanly with --kv-resident 16384 + --batch-mtp.'
        ),
    },
    'V1_Q4_0_AND_VRAM_RESERVE': {
        'q4_0_kvr16384_safe_on_q4_lite': True,
        'code_citations': (
            'generate.cpp:5146,5158; layer.cpp:758-765,813-870,996-1025,1244-1315 (kv_mode=1 main QSA); '
            'mtp.cpp:520-538,1271-1285,1660-1665,2266,2427 (kv_mode=2 MTP ring in Q4_0); '
            'conversation_snapshot.cpp:42-121,562-575; verify.cpp:2076-2082 (STRATA_DF_QB_Q4 default ON, '
            'verified on NVIDIA sm_86).'
        ),
        'vram_and_expert_estimates': {
            'k8v4_bytes_per_cell_qsa': 816,
            'q4_0_bytes_per_cell_qsa': 576,
            'q4_0_vram_savings_vs_k8v4_mib': 262.5,  # ~187.5 MiB (5x10 QSA @ 16384) + ~75 MiB (5 MTP rings)
            'C0_k8v4_vr2200_experts': '~9,652/10,240 (94.26%), 4x24K min VRAM ~1,433 MiB (< 1,536 floor)',
            'V1a_k8v4_vr2304_est_experts': '~9,588/10,240 (93.63%), 4x24K est min VRAM ~1,537 MiB',
            'V1b_q4_0_vr2200_est_experts': '~9,812/10,240 (95.82%)',
            'V1b_q4_0_vr2304_est_experts': '~9,748/10,240 (95.20%)',
        },
    },
}


# ---------------------------------------------------------------------------
# Candidate & log helpers
# ---------------------------------------------------------------------------

def read_mem_total_gib() -> float:
    for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
        if line.startswith('MemTotal:'):
            return int(line.split()[1]) / 1048576.0
    return 0.0


def build_c0_candidate(
    name: str = '4x128k_c0_k8v4_kvr16384_vr2200',
    *,
    kv: str = 'k8v4',
    vram_reserve_mib: int = 2200,
    extra_cli_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a 4x128K candidate on the sealed helpfix/strata binary matching picker_local_native.py."""
    cand = opt.build_strata_candidate(
        name,
        parallel=4,
        max_context=131072,
        kv=kv,
        vram_reserve_mib=vram_reserve_mib,
        kv_resident=16384,
        pool_workers=13,
        ple_io='ram',
        mtp_q4='all',
        spec=4,
        batch_mtp=True,
        extra_env=extra_env,
        model_name='qwen4-strata-4x128k',
    )
    if extra_cli_args:
        cand['args'] = list(cand['args']) + list(extra_cli_args)
    cand['extra_cli_args'] = list(extra_cli_args or [])
    cand['strata_exe'] = str(SEALED_STRATA_EXE)
    return cand


def parse_opt2_logs(engine_log_path: Path, server_log_path: Path) -> dict[str, Any]:
    """Parse standard Strata metrics plus conversation-cache and prefix-borrowing events."""
    res = opt.parse_strata_logs(engine_log_path, server_log_path)
    eng_txt = engine_log_path.read_text(encoding='utf-8', errors='replace') if engine_log_path.is_file() else ''
    srv_txt = server_log_path.read_text(encoding='utf-8', errors='replace') if server_log_path.is_file() else ''

    # Parse actual argv from first line of engine.log
    first_line = eng_txt.splitlines()[0] if eng_txt else ''
    def _extract_flag(flag: str) -> str | None:
        m = re.search(rf'{re.escape(flag)}\s+(\S+)', first_line)
        return m.group(1) if m else None

    parked_ev = re.findall(
        r'conversation cache:\s*parked\s+(\d+)\s+tokens.*?parked=(\d+)\s+bytes=(\d+)\s+evictions=(\d+)',
        eng_txt,
    )
    restored_ev = re.findall(
        r'conversation cache:\s*restored\s+(\d+)\s+tokens.*?parked=(\d+)\s+bytes=(\d+)',
        eng_txt,
    )
    borrowed_ev = re.findall(
        r'conversation cache:\s*borrowed\s+(\d+)\s+tokens.*?parked=(\d+)\s+bytes=(\d+)\s+borrowed=(\d+)',
        eng_txt,
    )
    skipped_ev = re.findall(r'conversation cache:\s*skip parking\s*\(([^)]+)\)', eng_txt)
    superseded_ev = re.findall(r'conversation cache:\s*dropped\s+(\d+)\s+superseded', eng_txt)

    max_parked_bytes = max((int(m[2]) for m in parked_ev), default=0)
    max_evictions = max((int(m[3]) for m in parked_ev), default=0)

    res.update({
        'argv_conv_cache_mib': _extract_flag('--conversation-cache-mib'),
        'argv_conv_cache_slots': _extract_flag('--conversation-cache-slots'),
        'argv_conv_cache_min_free_mib': _extract_flag('--conversation-cache-min-free-mib'),
        'argv_conv_cache_min_tokens': _extract_flag('--conversation-cache-min-tokens'),
        'conv_parks': len(parked_ev),
        'conv_restores': len(restored_ev),
        'conv_borrows': len(borrowed_ev),
        'conv_evictions_total': max_evictions,
        'conv_skipped_parks': len(skipped_ev),
        'conv_skipped_reasons': skipped_ev[:8],
        'conv_superseded_drops': sum(int(x) for x in superseded_ev),
        'conv_max_parked_mib': round(max_parked_bytes / (1024.0 * 1024.0), 1),
        'server_conv_budget_note': [
            ln.strip() for ln in srv_txt.splitlines() if 'conversation cache:' in ln
        ][:4],
    })
    return res


def write_receipt_atomic(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        'w', dir=path.parent, prefix='.strata-4x128k-opt2.', delete=False, encoding='utf-8'
    ) as tf:
        tmp = Path(tf.name)
        try:
            json.dump(doc, tf, indent=2)
            tf.write('\n')
            tf.flush()
            os.fsync(tf.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def warmup_4_slots(api_key: str, model: str) -> None:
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


def run_4x_decode_burst(api_key: str, model: str, burst_label: str, prompts: list[str]) -> dict[str, Any]:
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
    return {'burst': burst_label, **ov}


def make_4x_decode_prompts(variant: int = 0) -> list[str]:
    if variant == 0:
        return [
            f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 thread-safe LRU cache with TTL expiration using a doubly linked list. Output code only.',
            f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 binary min-heap priority queue supporting push, pop, peek, and decrease-key. Output code only.',
            f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 token-bucket rate limiter class supporting burst capacity, async wait, and per-key buckets. Output code only.',
            f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 trie (prefix tree) supporting insert, search, starts_with, delete, and autocomplete top-k. Output code only.',
        ]
    return [
        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 disjoint-set union (union-find) with path compression, union by rank, and rollback support. Output code only.',
        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 ring buffer (circular queue) with thread-safe blocking put/get and overflow metrics. Output code only.',
        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 consistent hashing ring with virtual nodes, node addition/removal, and key lookup. Output code only.',
        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 async task scheduler supporting cron-like intervals, jitter, retries, and graceful shutdown. Output code only.',
    ]


# ---------------------------------------------------------------------------
# Lever R1 Scorer: 6-agent x 2-turn (~6.3K unique) oversubscription + 4x decode
# ---------------------------------------------------------------------------

def score_r1_oversub(cand: dict[str, Any], label: str, api_key: str, work_dir: Path) -> dict[str, Any]:
    run_dir = work_dir / f'{label}_{cand["name"]}_{time.monotonic_ns()}'
    model = cand['model_name']
    ram_total_gib = read_mem_total_gib()
    set_gpu_state('switching', active_arm=cand['name'], current_run_id=run_dir.name)
    out: dict[str, Any] = {
        'label': label,
        'candidate': cand['name'],
        'extra_cli_args': cand.get('extra_cli_args', []),
    }

    with opt.DirectStrataServer(cand, api_key, run_dir) as srv:
        out['load_s'] = srv.load_s
        out['slots'] = srv.slots
        set_gpu_state('scoring', active_arm=cand['name'], current_run_id=run_dir.name)
        with opt.TelemetrySampler(watched_pid=srv.proc.pid if srv.proc else None) as mon:
            warmup_4_slots(api_key, model)

            # 1. 6-agent x 2-turn (~6.3K unique tokens each) oversubscription test
            session_tag = secrets.token_hex(4)
            convs: list[list[dict[str, str]]] = [
                [{'role': 'system', 'content': pexp.build_unique_agent_context(aid, session_tag, target_tokens=6144)}]
                for aid in range(6)
            ]
            turn_prompts = [
                'State your agent ID, primary owner code, and service cluster in one sentence.',
                'Now confirm your max_inflight setting and summarize the shard range in one sentence.',
            ]
            turns_summary: list[dict[str, Any]] = []
            for turn_idx in range(2):
                bar = threading.Barrier(6)

                def _run_agent(aid: int) -> dict[str, Any]:
                    convs[aid].append({'role': 'user', 'content': turn_prompts[turn_idx]})
                    r = opt.sse_chat_direct(
                        api_key, model, convs[aid],
                        max_tokens=96,
                        extra={'cache_prompt': True, 'seed': 400 + aid * 10 + turn_idx},
                        timeout=240,
                        barrier=bar,
                    )
                    convs[aid].append({'role': 'assistant', 'content': r['content']})
                    hit_pct = round(100.0 * r['cached_tokens'] / max(r['prompt_tokens'], 1), 1)
                    return {
                        'agent': aid,
                        'prompt_tokens': r['prompt_tokens'],
                        'cached_tokens': r['cached_tokens'],
                        'cache_hit_pct': hit_pct,
                        'cache_hit': r['cached_tokens'] >= int(0.5 * r['prompt_tokens']),
                        'completion_tokens': r['completion_tokens'],
                        'ttft_s': r['ttft_s'],
                        'wall_s': r['wall_s'],
                    }

                t_round0 = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                    res = [f.result() for f in [ex.submit(_run_agent, i) for i in range(6)]]
                round_wall = round(time.monotonic() - t_round0, 3)

                ttfts = [r['ttft_s'] for r in res]
                hits = sum(1 for r in res if r['cache_hit'])
                evictions = 6 - hits
                turns_summary.append({
                    'turn': turn_idx + 1,
                    'round_wall_s': round_wall,
                    'ttft_median_s': round(statistics.median(ttfts), 4),
                    'ttft_max_s': round(max(ttfts), 4),
                    'ttft_sorted_s': [round(x, 3) for x in sorted(ttfts)],
                    'prompt_tokens_mean': round(statistics.mean(r['prompt_tokens'] for r in res), 1),
                    'cached_tokens_per_agent': [r['cached_tokens'] for r in res],
                    'cache_hits': hits,
                    'cache_evictions': evictions,
                    'hit_rate_pct': round(100.0 * hits / 6.0, 1),
                    'agents': res,
                })

            out['oversub_6x2'] = turns_summary

            # 2. 4-stream parallel decode guardrail burst
            out['decode_burst'] = run_4x_decode_burst(api_key, model, 'r1_guard_burst', make_4x_decode_prompts(0))

        out['memory'] = mon.summary()

    out['engine_logs'] = parse_opt2_logs(run_dir / 'engine.log', run_dir / 'server.log')
    t2 = out['oversub_6x2'][1]
    ram_used_peak_gib = round(max(0.0, ram_total_gib - out['memory']['host_available_min_gib']), 2)
    out['summary'] = {
        'turn2_cache_hits': t2['cache_hits'],
        'turn2_cache_evictions': t2['cache_evictions'],
        'turn2_hit_rate_pct': t2['hit_rate_pct'],
        'turn2_ttft_median_s': t2['ttft_median_s'],
        'turn2_ttft_max_s': t2['ttft_max_s'],
        'turn2_round_wall_s': t2['round_wall_s'],
        'agg_4x_decode_tps': out['decode_burst']['agg_decode_tps'],
        'per_agent_4x_median_tps': out['decode_burst']['per_agent_median_tps'],
        'overlap_4x_ratio': out['decode_burst']['all_n_overlap_ratio'],
        'conv_parks': out['engine_logs']['conv_parks'],
        'conv_restores': out['engine_logs']['conv_restores'],
        'conv_evictions_engine': out['engine_logs']['conv_evictions_total'],
        'conv_max_parked_mib': out['engine_logs']['conv_max_parked_mib'],
        'gpu_free_min_mib': out['memory']['gpu_free_min_mib'],
        'ram_avail_min_gib': out['memory']['host_available_min_gib'],
        'ram_used_peak_gib': ram_used_peak_gib,
        'swap_max_bytes': out['memory']['swap_max_bytes'],
        'nonfinite_events': out['engine_logs']['nonfinite_events'],
        'floors_ok': out['memory']['floors_ok'],
    }
    print(f'R1_SCORE [{label}] ({cand["name"]}):', json.dumps(out['summary']), flush=True)
    return out


def run_aba_r1(c0: dict[str, Any], r1_cand: dict[str, Any], api_key: str, work_dir: Path) -> dict[str, Any]:
    print(f'\n=== ABA [R1_CONVERSATION_CACHE]: {c0["name"]} vs {r1_cand["name"]} ===', flush=True)
    a1 = score_r1_oversub(c0, 'R1_A1', api_key, work_dir)
    try:
        b = score_r1_oversub(r1_cand, 'R1_B', api_key, work_dir)
    except Exception as exc:
        print(f'ABA [R1] CANDIDATE FAILED: {exc}', flush=True)
        return {'lever': 'R1', 'passed': False, 'error': repr(exc), 'A1': a1}
    a2 = score_r1_oversub(c0, 'R1_A2', api_key, work_dir)

    a1_hits, b_hits, a2_hits = a1['summary']['turn2_cache_hits'], b['summary']['turn2_cache_hits'], a2['summary']['turn2_cache_hits']
    a1_med, b_med, a2_med = a1['summary']['turn2_ttft_median_s'], b['summary']['turn2_ttft_median_s'], a2['summary']['turn2_ttft_median_s']
    a1_max, b_max, a2_max = a1['summary']['turn2_ttft_max_s'], b['summary']['turn2_ttft_max_s'], a2['summary']['turn2_ttft_max_s']

    med_noise = abs(a1_med - a2_med) / max(min(a1_med, a2_med), 1e-6)
    worst_ctrl_med = min(a1_med, a2_med)
    med_speedup = (worst_ctrl_med - b_med) / max(worst_ctrl_med, 1e-6)
    worst_ctrl_max = min(a1_max, a2_max)
    max_speedup = (worst_ctrl_max - b_max) / max(worst_ctrl_max, 1e-6)

    dec_ctrl = min(a1['summary']['agg_4x_decode_tps'], a2['summary']['agg_4x_decode_tps'])
    dec_gain = (b['summary']['agg_4x_decode_tps'] - dec_ctrl) / max(dec_ctrl, 1e-6)

    hits_better = b_hits > max(a1_hits, a2_hits)
    ttft_better = (b_med < worst_ctrl_med and med_speedup > max(med_noise, 0.03)) or (b_max < worst_ctrl_max and max_speedup > 0.15)
    valid = (
        b['summary']['floors_ok']
        and b['summary']['nonfinite_events'] == 0
        and dec_gain >= -0.04
    )
    passed = valid and (hits_better or ttft_better)
    verdict = {
        'lever': 'R1_CONVERSATION_CACHE',
        'control': c0['name'],
        'candidate': r1_cand['name'],
        'passed': passed,
        'valid': valid,
        'turn2_cache_hits': {'A1': a1_hits, 'B': b_hits, 'A2': a2_hits},
        'turn2_ttft_median_s': {'A1': a1_med, 'B': b_med, 'A2': a2_med},
        'turn2_ttft_max_s': {'A1': a1_max, 'B': b_max, 'A2': a2_max},
        'med_ttft_noise': round(med_noise, 4),
        'med_ttft_gain': round(med_speedup, 4),
        'max_ttft_gain': round(max_speedup, 4),
        'decode_gain': round(dec_gain, 4),
        'A1': a1,
        'B': b,
        'A2': a2,
    }
    print(
        f'ABA_VERDICT [R1]: passed={passed} hits={a1_hits}->{b_hits}->{a2_hits}/6 '
        f'med_ttft={a1_med}s->{b_med}s->{a2_med}s max_ttft={a1_max}s->{b_max}s->{a2_max}s '
        f'dec_gain={dec_gain:+.2%} vram_min={b["summary"]["gpu_free_min_mib"]}MiB '
        f'ram_min={b["summary"]["ram_avail_min_gib"]}GiB',
        flush=True,
    )
    return verdict


# ---------------------------------------------------------------------------
# Lever R2 Scorer: 1 warm system-prompt agent + 4 cold sibling subagents (4.1K)
# ---------------------------------------------------------------------------

def score_r2_shared_prefix(
    cand: dict[str, Any],
    label: str,
    api_key: str,
    work_dir: Path,
    *,
    use_strata_prefix: bool,
) -> dict[str, Any]:
    run_dir = work_dir / f'{label}_{cand["name"]}_{time.monotonic_ns()}'
    model = cand['model_name']
    set_gpu_state('switching', active_arm=cand['name'], current_run_id=run_dir.name)
    out: dict[str, Any] = {
        'label': label,
        'candidate': cand['name'],
        'use_strata_prefix': use_strata_prefix,
    }

    with opt.DirectStrataServer(cand, api_key, run_dir) as srv:
        out['load_s'] = srv.load_s
        out['slots'] = srv.slots
        set_gpu_state('scoring', active_arm=cand['name'], current_run_id=run_dir.name)
        with opt.TelemetrySampler(watched_pid=srv.proc.pid if srv.proc else None) as mon:
            warmup_4_slots(api_key, model)

            session_tag = secrets.token_hex(4)
            shared_sys = pexp.build_shared_codebase_system(session_tag, target_tokens=4096)

            req_extra: dict[str, Any] = {'cache_prompt': True}
            if use_strata_prefix:
                req_extra['strata_prefix'] = {'messages': 1}

            # Step 1: 1 warm agent establishes the 4.1K shared system prompt
            warm_res = opt.sse_chat_direct(
                api_key, model,
                [
                    panel.message('system', shared_sys),
                    panel.message('user', 'Warmup architect: list the 4 core subsystem IDs in one concise line.'),
                ],
                max_tokens=96,
                extra={**req_extra, 'seed': 500},
                timeout=180,
            )

            # Step 2: 4 cold sibling subagents arrive simultaneously sharing the exact 4.1K system prompt
            sibling_prompts = [
                'Subagent 1: Review SUBSYS_AUTH_01 and Module M000/M004. Write a concise Python validator helper for mTLS certificate expiry and HMAC checks.',
                'Subagent 2: Review SUBSYS_SCHED_02 and Module M001/M005. Write a concise Python 4-slot priority admission queue with cancellation checks.',
                'Subagent 3: Review SUBSYS_KV_03 and Module M002/M006. Write a concise Python ring-buffer page-residency tracker for 16384 resident cells.',
                'Subagent 4: Review SUBSYS_TELEM_04 and Module M003/M007. Write a concise Python monotonic latency histogram and VRAM floor watchdog.',
            ]
            bar = threading.Barrier(4)
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        opt.sse_chat_direct, api_key, model,
                        [
                            panel.message('system', shared_sys),
                            panel.message('user', p),
                        ],
                        max_tokens=220,
                        extra={**req_extra, 'seed': 510 + idx},
                        timeout=180,
                        barrier=bar,
                    )
                    for idx, p in enumerate(sibling_prompts)
                ]
                sib_res = [f.result() for f in futs]

            ov = opt.compute_overlap_metrics(sib_res, t0)
            sib_cached = [r['cached_tokens'] for r in sib_res]
            sib_ttfts = [r['ttft_s'] for r in sib_res]
            sib_ptoks = [r['prompt_tokens'] for r in sib_res]
            sib_hits = sum(1 for c in sib_cached if c >= 3000)

            out['warm_agent'] = {
                'prompt_tokens': warm_res['prompt_tokens'],
                'cached_tokens': warm_res['cached_tokens'],
                'ttft_s': warm_res['ttft_s'],
                'wall_s': warm_res['wall_s'],
            }
            out['cold_siblings_4x'] = {
                'prompt_tokens': sib_ptoks,
                'cached_tokens': sib_cached,
                'siblings_hitting_cache': sib_hits,
                'ttft_median_s': round(statistics.median(sib_ttfts), 4),
                'ttft_min_s': round(min(sib_ttfts), 4),
                'ttft_max_s': round(max(sib_ttfts), 4),
                'ttfts_s': sib_ttfts,
                'overlap': ov,
            }

        out['memory'] = mon.summary()

    out['engine_logs'] = parse_opt2_logs(run_dir / 'engine.log', run_dir / 'server.log')
    cs = out['cold_siblings_4x']
    out['summary'] = {
        'use_strata_prefix': use_strata_prefix,
        'warm_prompt_tokens': out['warm_agent']['prompt_tokens'],
        'warm_ttft_s': out['warm_agent']['ttft_s'],
        'siblings_hitting_cache': cs['siblings_hitting_cache'],
        'siblings_cached_tokens': cs['cached_tokens'],
        'sibling_ttft_median_s': cs['ttft_median_s'],
        'sibling_ttft_max_s': cs['ttft_max_s'],
        'siblings_wall_s': cs['overlap']['wall_all_s'],
        'siblings_4x_agg_decode_tps': cs['overlap']['agg_decode_tps'],
        'siblings_4x_per_agent_median_tps': cs['overlap']['per_agent_median_tps'],
        'conv_borrows': out['engine_logs']['conv_borrows'],
        'gpu_free_min_mib': out['memory']['gpu_free_min_mib'],
        'ram_avail_min_gib': out['memory']['host_available_min_gib'],
        'swap_max_bytes': out['memory']['swap_max_bytes'],
        'nonfinite_events': out['engine_logs']['nonfinite_events'],
        'floors_ok': out['memory']['floors_ok'],
    }
    print(f'R2_SCORE [{label}] (strata_prefix={use_strata_prefix}):', json.dumps(out['summary']), flush=True)
    return out


def run_aba_r2(c0: dict[str, Any], api_key: str, work_dir: Path) -> dict[str, Any]:
    print(f'\n=== ABA [R2_SHARED_PREFIX_ROOT]: strata_prefix off vs on on {c0["name"]} ===', flush=True)
    a1 = score_r2_shared_prefix(c0, 'R2_A1_off', api_key, work_dir, use_strata_prefix=False)
    try:
        b = score_r2_shared_prefix(c0, 'R2_B_on', api_key, work_dir, use_strata_prefix=True)
    except Exception as exc:
        print(f'ABA [R2] CANDIDATE FAILED: {exc}', flush=True)
        return {'lever': 'R2', 'passed': False, 'error': repr(exc), 'A1': a1}
    a2 = score_r2_shared_prefix(c0, 'R2_A2_off', api_key, work_dir, use_strata_prefix=False)

    a1_med, b_med, a2_med = a1['summary']['sibling_ttft_median_s'], b['summary']['sibling_ttft_median_s'], a2['summary']['sibling_ttft_median_s']
    a1_hits, b_hits, a2_hits = a1['summary']['siblings_hitting_cache'], b['summary']['siblings_hitting_cache'], a2['summary']['siblings_hitting_cache']
    noise = abs(a1_med - a2_med) / max(min(a1_med, a2_med), 1e-6)
    worst_ctrl = min(a1_med, a2_med)
    ttft_gain = (worst_ctrl - b_med) / max(worst_ctrl, 1e-6)

    dec_ctrl = min(a1['summary']['siblings_4x_agg_decode_tps'], a2['summary']['siblings_4x_agg_decode_tps'])
    dec_gain = (b['summary']['siblings_4x_agg_decode_tps'] - dec_ctrl) / max(dec_ctrl, 1e-6)

    valid = b['summary']['floors_ok'] and b['summary']['nonfinite_events'] == 0 and dec_gain >= -0.05
    passed = valid and b_hits > max(a1_hits, a2_hits) and b_med < worst_ctrl and ttft_gain > max(noise, 0.05)

    verdict = {
        'lever': 'R2_SHARED_PREFIX_ROOT',
        'control': 'strata_prefix=off',
        'candidate': 'strata_prefix={"messages":1}',
        'passed': passed,
        'valid': valid,
        'siblings_hitting_cache': {'A1': a1_hits, 'B': b_hits, 'A2': a2_hits},
        'sibling_ttft_median_s': {'A1': a1_med, 'B': b_med, 'A2': a2_med},
        'ttft_noise': round(noise, 4),
        'ttft_gain': round(ttft_gain, 4),
        'decode_gain': round(dec_gain, 4),
        'A1': a1,
        'B': b,
        'A2': a2,
    }
    print(
        f'ABA_VERDICT [R2]: passed={passed} hits={a1_hits}->{b_hits}->{a2_hits}/4 '
        f'sib_med_ttft={a1_med}s->{b_med}s->{a2_med}s gain={ttft_gain:+.2%} '
        f'dec_gain={dec_gain:+.2%}',
        flush=True,
    )
    return verdict


# ---------------------------------------------------------------------------
# Lever V1a / V1b Scorer: 4x24K Stress + Full Qualification Suite
# ---------------------------------------------------------------------------

def run_4x24k_stress_direct(api_key: str, model: str) -> dict[str, Any]:
    """4-way simultaneous ~24K-token (~97K total) stress test with 4/4 dual-fact JSON grading and VRAM floor."""
    specs = []
    for i in range(4):
        bug_code = f'BUG_CFG_{i}_{secrets.token_hex(4).upper()}'
        audit_tok = f'AUDIT_TOKEN_{i}_{secrets.token_hex(4).upper()}'
        bundle = pexp.build_24k_bundle(i, bug_code, audit_tok, target_tokens=24000)
        specs.append((i, bug_code, audit_tok, bundle))

    bar = threading.Barrier(4)
    t_start = time.monotonic()
    with opt.TelemetrySampler(watched_pid=None) as mon_4x24k:
        def _worker(idx: int, bug_code: str, audit_tok: str, bundle: str) -> dict[str, Any]:
            r = opt.sse_chat_direct(
                api_key, model,
                [panel.message('user', bundle)],
                max_tokens=256,
                extra={'seed': 600 + idx, 'cache_prompt': False},
                timeout=360,
                barrier=bar,
            )
            obj, strict_raw, _ = pexp.extract_json_object(r['content'])
            got_bug = str(obj.get('bug_code', '')).strip() if obj else ''
            got_tok = str(obj.get('audit_token', '')).strip() if obj else ''
            bug_ok = (bug_code in got_bug) or (bug_code in r['content'])
            tok_ok = (audit_tok in got_tok) or (audit_tok in r['content'])
            return {
                'agent': idx,
                'prompt_tokens': r['prompt_tokens'],
                'completion_tokens': r['completion_tokens'],
                'ttft_s': r['ttft_s'],
                'wall_s': r['wall_s'],
                'json_ok': obj is not None,
                'strict_raw': strict_raw,
                'bug_ok': bug_ok,
                'audit_ok': tok_ok,
                'dual_fact_ok': bug_ok and tok_ok,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rows = [f.result() for f in [ex.submit(_worker, *sp) for sp in specs]]
    wall_s = round(time.monotonic() - t_start, 3)
    mem = mon_4x24k.summary()

    total_ptoks = sum(r['prompt_tokens'] for r in rows)
    max_ttft = max(r['ttft_s'] for r in rows)
    pass_count = sum(1 for r in rows if r['dual_fact_ok'])
    return {
        'wall_s': wall_s,
        'total_prompt_tokens': total_ptoks,
        'max_ttft_s': round(max_ttft, 3),
        'wall_prefill_tps': round(total_ptoks / max(wall_s, 1e-6), 1),
        'agg_prefill_tps': round(total_ptoks / max(max_ttft, 1e-6), 1),
        'dual_fact_pass_count': pass_count,
        'all_4x24k_ok': pass_count == 4,
        'min_vram_free_mib': mem['gpu_free_min_mib'],
        'vram_floor_ok': mem['gpu_free_min_mib'] >= VRAM_FLOOR_MIB,
        'ram_avail_min_gib': mem['host_available_min_gib'],
        'swap_max_bytes': mem['swap_max_bytes'],
        'agents': rows,
    }


def score_v1_full_stress(cand: dict[str, Any], label: str, api_key: str, work_dir: Path) -> dict[str, Any]:
    """Full V1 qualification + 4x24K simultaneous stress scorer."""
    run_dir = work_dir / f'{label}_{cand["name"]}_{time.monotonic_ns()}'
    model = cand['model_name']
    set_gpu_state('switching', active_arm=cand['name'], current_run_id=run_dir.name)
    out: dict[str, Any] = {
        'label': label,
        'candidate': cand['name'],
        'kv': cand['kv'],
        'kv_resident': cand['kv_resident'],
        'vram_reserve_mib': cand['vram_reserve_mib'],
        'extra_cli_args': cand.get('extra_cli_args', []),
        'parallel_4x_code_bursts': [],
    }

    with opt.DirectStrataServer(cand, api_key, run_dir) as srv:
        out['load_s'] = srv.load_s
        out['slots'] = srv.slots
        set_gpu_state('scoring', active_arm=cand['name'], current_run_id=run_dir.name)
        with opt.TelemetrySampler(watched_pid=srv.proc.pid if srv.proc else None) as mon:
            warmup_4_slots(api_key, model)

            # 1. 4x24K simultaneous long-context stress (critical VRAM floor gate!)
            out['stress_4x24k'] = run_4x24k_stress_direct(api_key, model)

            # 2. Two 4-stream parallel code decode bursts (320 tok each)
            for b_idx in range(2):
                out['parallel_4x_code_bursts'].append(
                    run_4x_decode_burst(api_key, model, f'burst_{b_idx + 1}', make_4x_decode_prompts(b_idx))
                )

            # 3. Solo decode (code + prose)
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

            # 4. Four simultaneous scored coding tasks (panel.TASKS[0..3], 152/152 cases)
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

            # 5. Long-context needles (65K & 128K)
            out['needles'] = opt.run_long_needles_direct(api_key, model, [65536, 128000])

        out['memory'] = mon.summary()

    out['engine_logs'] = parse_opt2_logs(run_dir / 'engine.log', run_dir / 'server.log')
    agg_4x = statistics.mean(b['agg_decode_tps'] for b in out['parallel_4x_code_bursts'])
    wall_agg_4x = statistics.mean(b['wall_agg_tps'] for b in out['parallel_4x_code_bursts'])
    per_agent_4x = statistics.median(r for b in out['parallel_4x_code_bursts'] for r in b['per_agent_tps'])
    overlap_4x = statistics.mean(b['all_n_overlap_ratio'] for b in out['parallel_4x_code_bursts'])
    concurrency_4x = statistics.mean(b['mean_active_concurrency'] for b in out['parallel_4x_code_bursts'])
    true_par_ok = all(b['true_parallel_ok'] for b in out['parallel_4x_code_bursts'])
    needles_ok = all(r['exact_ok'] and r['gpu_free_mib'] >= VRAM_FLOOR_MIB for r in out['needles'])
    s4 = out['stress_4x24k']

    min_vram_overall = min(out['memory']['gpu_free_min_mib'], s4['min_vram_free_mib'])
    floors_ok = (
        out['memory']['floors_ok']
        and min_vram_overall >= VRAM_FLOOR_MIB
        and s4['vram_floor_ok']
    )
    qualified = (
        floors_ok
        and s4['all_4x24k_ok']
        and true_par_ok
        and out['scored_4x_coding']['all_correct']
        and needles_ok
        and out['engine_logs']['nonfinite_events'] == 0
    )

    out['summary'] = {
        'stress_4x24k_dual_fact': f"{s4['dual_fact_pass_count']}/4",
        'stress_4x24k_ok': s4['all_4x24k_ok'],
        'stress_4x24k_wall_s': s4['wall_s'],
        'stress_4x24k_prefill_tps': s4['wall_prefill_tps'],
        'stress_4x24k_min_vram_mib': s4['min_vram_free_mib'],
        'agg_4x_decode_tps': round(agg_4x, 2),
        'wall_4x_agg_tps': round(wall_agg_4x, 2),
        'per_agent_4x_median_tps': round(per_agent_4x, 2),
        'overlap_4x_ratio': round(overlap_4x, 4),
        'mean_active_concurrency': round(concurrency_4x, 3),
        'true_parallel_ok': true_par_ok,
        'solo_code_tps': out['solo']['code_decode_tps'],
        'solo_prose_tps': out['solo']['prose_decode_tps'],
        'scored_4x_cases': f"{out['scored_4x_coding']['passed_cases']}/{out['scored_4x_coding']['total_cases']}",
        'scored_4x_ok': out['scored_4x_coding']['all_correct'],
        'long_needles_ok': needles_ok,
        'resident_experts': out['engine_logs']['resident_experts'],
        'resident_pct': out['engine_logs']['resident_pct'],
        'gpu_free_min_mib': min_vram_overall,
        'ram_avail_min_gib': out['memory']['host_available_min_gib'],
        'swap_max_bytes': out['memory']['swap_max_bytes'],
        'nonfinite_events': out['engine_logs']['nonfinite_events'],
        'floors_ok': floors_ok,
        'qualified': qualified,
    }
    print(f'V1_SCORE [{label}] ({cand["name"]}):', json.dumps(out['summary']), flush=True)
    return out


def _eval_v1_vs_controls(a1: dict[str, Any], b: dict[str, Any], a2: dict[str, Any]) -> dict[str, Any]:
    dec_ctrl = min(a1['summary']['agg_4x_decode_tps'], a2['summary']['agg_4x_decode_tps'])
    dec_gain = (b['summary']['agg_4x_decode_tps'] - dec_ctrl) / max(dec_ctrl, 1e-6)
    solo_ctrl = min(a1['summary']['solo_code_tps'], a2['summary']['solo_code_tps'])
    solo_gain = (b['summary']['solo_code_tps'] - solo_ctrl) / max(solo_ctrl, 1e-6)

    vram_ctrl = max(a1['summary']['stress_4x24k_min_vram_mib'], a2['summary']['stress_4x24k_min_vram_mib'])
    vram_gain_mib = b['summary']['stress_4x24k_min_vram_mib'] - vram_ctrl
    passed = (
        b['summary']['qualified']
        and b['summary']['stress_4x24k_min_vram_mib'] >= VRAM_FLOOR_MIB
        and dec_gain >= -0.04
        and solo_gain >= -0.05
    )
    return {
        'passed': passed,
        'qualified': b['summary']['qualified'],
        'stress_4x24k_min_vram_mib': {
            'A1': a1['summary']['stress_4x24k_min_vram_mib'],
            'B': b['summary']['stress_4x24k_min_vram_mib'],
            'A2': a2['summary']['stress_4x24k_min_vram_mib'],
            'gain_vs_best_ctrl_mib': vram_gain_mib,
        },
        'agg_4x_decode_tps': {
            'A1': a1['summary']['agg_4x_decode_tps'],
            'B': b['summary']['agg_4x_decode_tps'],
            'A2': a2['summary']['agg_4x_decode_tps'],
            'gain_vs_min_ctrl': round(dec_gain, 4),
        },
        'solo_code_tps': {
            'A1': a1['summary']['solo_code_tps'],
            'B': b['summary']['solo_code_tps'],
            'A2': a2['summary']['solo_code_tps'],
            'gain_vs_min_ctrl': round(solo_gain, 4),
        },
        'resident_experts': {
            'A1': a1['summary']['resident_experts'],
            'B': b['summary']['resident_experts'],
            'A2': a2['summary']['resident_experts'],
        },
    }


def run_aba_v1(
    c0: dict[str, Any],
    b_cand: dict[str, Any],
    lever_name: str,
    api_key: str,
    work_dir: Path,
    *,
    b_fallback_cand: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print(f'\n=== ABA [{lever_name}]: {c0["name"]} vs {b_cand["name"]} ===', flush=True)
    a1 = score_v1_full_stress(c0, f'{lever_name}_A1', api_key, work_dir)
    b_fallback_res = None
    try:
        b = score_v1_full_stress(b_cand, f'{lever_name}_B', api_key, work_dir)
    except Exception as exc:
        print(f'ABA [{lever_name}] CANDIDATE FAILED: {exc}', flush=True)
        return {'lever': lever_name, 'passed': False, 'error': repr(exc), 'A1': a1}

    # For V1b: if --kv q4_0 --vram-reserve-mib 2200 dipped below 1,536 MiB under 4x24K,
    # automatically evaluate the 2304 MiB reserve arm before closing the A2 bracket.
    if (
        b_fallback_cand is not None
        and b['summary']['gpu_free_min_mib'] < VRAM_FLOOR_MIB
        and b['summary']['nonfinite_events'] == 0
    ):
        print(
            f'ABA [{lever_name}]: {b_cand["name"]} min free VRAM {b["summary"]["gpu_free_min_mib"]} MiB '
            f'< {VRAM_FLOOR_MIB} MiB floor; evaluating fallback {b_fallback_cand["name"]} before A2.',
            flush=True,
        )
        try:
            b_fallback_res = score_v1_full_stress(b_fallback_cand, f'{lever_name}_B_vr2304', api_key, work_dir)
        except Exception as exc:
            print(f'ABA [{lever_name}] FALLBACK FAILED: {exc}', flush=True)
            b_fallback_res = {'candidate': b_fallback_cand['name'], 'error': repr(exc), 'summary': {'qualified': False}}

    a2 = score_v1_full_stress(c0, f'{lever_name}_A2', api_key, work_dir)

    ev_b = _eval_v1_vs_controls(a1, b, a2)
    ev_fb = (
        _eval_v1_vs_controls(a1, b_fallback_res, a2)
        if b_fallback_res is not None and 'summary' in b_fallback_res and 'gpu_free_min_mib' in b_fallback_res['summary']
        else None
    )
    winner_name = None
    if ev_b['passed']:
        winner_name = b_cand['name']
    elif ev_fb is not None and ev_fb['passed']:
        winner_name = b_fallback_cand['name'] if b_fallback_cand else None

    verdict = {
        'lever': lever_name,
        'control': c0['name'],
        'candidate': b_cand['name'],
        'fallback_candidate': b_fallback_cand['name'] if b_fallback_cand else None,
        'passed': winner_name is not None,
        'winner': winner_name,
        'eval_B': ev_b,
        'eval_B_fallback': ev_fb,
        'A1': a1,
        'B': b,
        'B_fallback': b_fallback_res,
        'A2': a2,
    }
    print(
        f'ABA_VERDICT [{lever_name}]: passed={verdict["passed"]} winner={winner_name} '
        f'B_vram={b["summary"]["stress_4x24k_min_vram_mib"]}MiB '
        f'B_dec={b["summary"]["agg_4x_decode_tps"]}tok/s B_exp={b["summary"]["resident_experts"]}',
        flush=True,
    )
    return verdict


# ---------------------------------------------------------------------------
# Campaign plan & CLI
# ---------------------------------------------------------------------------

def build_campaign_plan() -> dict[str, Any]:
    c0 = build_c0_candidate('4x128k_c0_k8v4_kvr16384_vr2200', kv='k8v4', vram_reserve_mib=2200)
    r1 = build_c0_candidate(
        '4x128k_r1_convslots8_mib12288_floor8192',
        kv='k8v4',
        vram_reserve_mib=2200,
        extra_cli_args=[
            '--conversation-cache-slots', '8',
            '--conversation-cache-mib', '12288',
            '--conversation-cache-min-free-mib', '8192',
        ],
    )
    v1a = build_c0_candidate('4x128k_v1a_k8v4_kvr16384_vr2304', kv='k8v4', vram_reserve_mib=2304)
    v1b_2200 = build_c0_candidate('4x128k_v1b_q4_0_kvr16384_vr2200', kv='q4_0', vram_reserve_mib=2200)
    v1b_2304 = build_c0_candidate('4x128k_v1b_q4_0_kvr16384_vr2304', kv='q4_0', vram_reserve_mib=2304)
    return {
        'C0': c0,
        'R1': r1,
        'R2': {'candidate': c0, 'request_field': {'strata_prefix': {'messages': 1}}},
        'V1a': v1a,
        'V1b_vr2200': v1b_2200,
        'V1b_vr2304': v1b_2304,
    }


def run_dry_run(selected_levers: list[str]) -> int:
    missing = opt.validate_runtime_files()
    plan = build_campaign_plan()

    preview = {
        'dry_run': True,
        'timestamp_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'selected_levers': selected_levers,
        'runtime_check': {
            'ok': len(missing) == 0,
            'missing': missing,
            'sealed_strata_exe': str(SEALED_STRATA_EXE),
            'python_exe': str(opt._PYTHON),
            'picker_native_py': str(opt._PICKER_NATIVE_PY),
            'campaign_lock': str(CAMPAIGN_LOCK),
            'switch_lock': str(SWITCH_LOCK),
            'receipt_path': str(RECEIPT),
        },
        'floors': {
            'vram_free_min_mib': VRAM_FLOOR_MIB,
            'ram_avail_min_gib': RAM_FLOOR_GIB,
            'swap_max_bytes': 0,
        },
        'code_audit_findings': CODE_AUDIT_FINDINGS,
        'baseline_C0': plan['C0'],
        'levers_plan': {
            'R1_CONVERSATION_CACHE': {
                'enabled': 'R1' in selected_levers,
                'aba_order': ['A1 (C0)', 'B (R1)', 'A2 (C0)'],
                'candidate': plan['R1'],
                'workload': '6-agent x 2-turn (~6.3K unique tokens each) oversubscription + 4-stream decode burst',
            },
            'R2_SHARED_PREFIX_ROOT': {
                'enabled': 'R2' in selected_levers,
                'aba_order': ['A1 (C0, strata_prefix=off)', 'B (C0, strata_prefix={"messages":1})', 'A2 (C0, strata_prefix=off)'],
                'request_field': plan['R2']['request_field'],
                'workload': '1 warm 4.1K system-prompt agent + 4 cold sibling subagents arriving simultaneously',
            },
            'V1a_VRAM_RESERVE_2304': {
                'enabled': 'V1a' in selected_levers,
                'aba_order': ['A1 (C0)', 'B (V1a k8v4 vr2304)', 'A2 (C0)'],
                'candidate': plan['V1a'],
                'workload': '4x24K stress (4/4 dual-fact + >=1536 MiB VRAM) + 4x decode + solo + 152/152 coding + 65K/128K needles',
            },
            'V1b_KV_Q4_0': {
                'enabled': 'V1b' in selected_levers,
                'aba_order': ['A1 (C0)', 'B (V1b q4_0 vr2200)', '[B_fallback (V1b q4_0 vr2304) if VRAM < 1536 MiB]', 'A2 (C0)'],
                'candidate': plan['V1b_vr2200'],
                'fallback_candidate': plan['V1b_vr2304'],
                'workload': '4x24K stress (4/4 dual-fact + >=1536 MiB VRAM) + 4x decode + solo + 152/152 coding + 65K/128K needles',
            },
        },
        'restore_command': [
            'flock', '-xn', '--close', str(SWITCH_LOCK),
            str(SWITCH_SCRIPT), '--switch-lease', 'local', FALLBACK_MODEL,
        ],
    }
    print(json.dumps(preview, indent=2))
    if missing:
        print(f'DRY_RUN_FAILED: missing files: {missing}', file=sys.stderr)
        return 1
    print('DRY_RUN_OK: all binaries, weights, scripts, and A/B/A lever configs verified (GPU untouched).')
    return 0


def parse_levers(raw: str) -> list[str]:
    if raw.strip().lower() == 'all':
        return list(VALID_LEVERS)
    out = [x.strip() for x in raw.split(',') if x.strip()]
    bad = [x for x in out if x not in VALID_LEVERS]
    if bad:
        raise ValueError(f'Unknown lever(s): {bad}; valid choices: {VALID_LEVERS} or "all"')
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Sybil Phase 2 A/B/A optimization campaign for qwen4-strata-4x128k on infer'
    )
    parser.add_argument(
        '--levers',
        default='all',
        help='Comma-separated levers to run from {R1,R2,V1a,V1b} or "all" (default: all)',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate files, audit findings, and candidate commands without touching GPU or picker-local.service',
    )
    args = parser.parse_args()
    selected_levers = parse_levers(args.levers)

    if args.dry_run:
        return run_dry_run(selected_levers)

    os.umask(0o077)
    missing = opt.validate_runtime_files()
    if missing:
        raise FileNotFoundError(f'Runtime preflight failed: {missing}')

    api_key = opt.load_api_key()
    started = time.time()
    work_dir = HERE / f'strata-4x128k-opt2-{time.time_ns()}'
    work_dir.mkdir(mode=0o700, parents=True)

    plan = build_campaign_plan()
    receipt: dict[str, Any] = {
        'status': 'running',
        'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'selected_levers': selected_levers,
        'work_dir': str(work_dir),
        'sealed_strata_exe': str(SEALED_STRATA_EXE),
        'code_audit_findings': CODE_AUDIT_FINDINGS,
        'results': {},
        'winners': {},
        'restore_fallback_s': None,
    }
    set_worker('strata-4x128k-opt2', status='running', pid=os.getpid(), receipt=str(RECEIPT))

    CAMPAIGN_LOCK.parent.mkdir(parents=True, exist_ok=True)
    require_shared_data_root()
    with CAMPAIGN_LOCK.open('a+b') as camp_fh:
        fcntl.flock(camp_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        switch_fh = None
        try:
            switch_fh = SWITCH_LOCK.open('a+b')
            fcntl.flock(switch_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            set_gpu_state('switching', active_arm='strata-4x128k-opt2', current_run_id=work_dir.name)
            opt.stop_picker_local()

            c0 = plan['C0']

            if 'R1' in selected_levers:
                r1_res = run_aba_r1(c0, plan['R1'], api_key, work_dir)
                receipt['results']['R1'] = r1_res
                receipt['winners']['R1'] = plan['R1']['name'] if r1_res.get('passed') else c0['name']
                write_receipt_atomic(RECEIPT, receipt)

            if 'R2' in selected_levers:
                r2_res = run_aba_r2(c0, api_key, work_dir)
                receipt['results']['R2'] = r2_res
                receipt['winners']['R2'] = 'strata_prefix={"messages":1}' if r2_res.get('passed') else 'off'
                write_receipt_atomic(RECEIPT, receipt)

            if 'V1a' in selected_levers:
                v1a_res = run_aba_v1(c0, plan['V1a'], 'V1a_VRAM_RESERVE_2304', api_key, work_dir)
                receipt['results']['V1a'] = v1a_res
                receipt['winners']['V1a'] = v1a_res.get('winner')
                write_receipt_atomic(RECEIPT, receipt)

            if 'V1b' in selected_levers:
                v1b_res = run_aba_v1(
                    c0, plan['V1b_vr2200'], 'V1b_KV_Q4_0', api_key, work_dir,
                    b_fallback_cand=plan['V1b_vr2304'],
                )
                receipt['results']['V1b'] = v1b_res
                receipt['winners']['V1b'] = v1b_res.get('winner')
                write_receipt_atomic(RECEIPT, receipt)

            receipt['status'] = 'completed'
        except BaseException as exc:
            receipt['status'] = 'failed'
            receipt['error'] = repr(exc)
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
                set_gpu_state('switching', active_arm=FALLBACK_ARM, current_run_id=work_dir.name + '-restore')
                receipt['restore_fallback_s'] = opt.restore_fallback_qwen4(work_dir)
                set_gpu_state('idle', active_arm=FALLBACK_ARM)
            except Exception as restore_exc:
                receipt['restore_error'] = repr(restore_exc)
                set_gpu_state('error', active_arm=FALLBACK_ARM)
                print(f'CRITICAL: Failed to restore {FALLBACK_MODEL}: {restore_exc}', file=sys.stderr, flush=True)
            finally:
                receipt['elapsed_s'] = round(time.time() - started, 2)
                receipt['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
                write_receipt_atomic(RECEIPT, receipt)
                set_worker('strata-4x128k-opt2', status=receipt['status'], receipt=str(RECEIPT))

    print(f'\nCAMPAIGN COMPLETE. Receipt written to {RECEIPT}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
