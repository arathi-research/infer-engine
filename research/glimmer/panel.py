"""Greedy Python continuations on private llama-server slots (--no-context-shift)."""

import ast
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Barrier
from time import perf_counter


@dataclass(frozen=True)
class _Case:
    kind: str
    signature: str
    prompt: str
    answer: str


def _case(seed, turn, lane):
    # Keep a lane's inputs stable even when changing the number of clients.
    index = 4 * turn + lane
    tag = f"{seed}_{index}"
    if (turn + lane) % 2 == 0:
        kind = "edit"
        signature = f"def export_{tag}(rows):"
        key = f"value_{index}"
        source = (
            '    result = []\n'
            '    for row in rows:\n'
            '        if row["active"]:\n'
            '            result.append((row["id"], row["value"].strip()))\n'
            '    return result'
        )
        instruction = (
            f"Port this exporter to a new schema. Replace only the key 'value' with '{key}'. "
            "Keep all other code unchanged.\n```python\ndef export_old(rows):\n"
            f"{source}\n```"
        )
        answer = source.replace('"value"', f'"{key}"')
    else:
        kind = "novel"
        signature = f"def invoice_{tag}(units, price):"
        fee = 10 + index
        rate = 3 + seed % 13
        instruction = (
            "Compute an invoice in integer cents. Use exactly these five statements in order:\n"
            "1. Set subtotal to units times price.\n"
            f"2. Set tax to subtotal times {rate}, floor divided by 100.\n"
            f"3. Set shipping to the maximum of {fee} and units times 2, in that order.\n"
            "4. Set total to subtotal plus tax plus shipping, in that order.\n"
            "5. Return the tuple of subtotal, tax, shipping and total."
        )
        answer = (
            '    subtotal = units * price\n'
            f'    tax = subtotal * {rate} // 100\n'
            f'    shipping = max({fee}, units * 2)\n'
            '    total = subtotal + tax + shipping\n'
            '    return subtotal, tax, shipping, total'
        )
    prompt = f"{instruction}\nComplete the indented function body, then close the code fence.\n```python\n{signature}\n"
    return _Case(kind, signature, prompt, answer)


def _grade(case, content, stop_type, truncated):
    if truncated:
        return "context_truncated"
    if stop_type == "limit":
        return "length"
    if stop_type not in ("word", "eos") or not content.strip():
        return "format"
    # Compare the entire module, not a prefix or an extracted return expression.
    prefix = case.signature + "\n"
    try:
        actual = ast.dump(ast.parse(prefix + content))
    except (SyntaxError, ValueError, RecursionError):
        return "format"
    return "solved" if actual == ast.dump(ast.parse(prefix + case.answer)) else "silent_miss"


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("invalid token count")
    return value


def _timings(reply):
    raw = reply["timings"]
    timings = {key: _count(raw[key]) for key in ("cache_n", "prompt_n", "predicted_n")}
    if timings["cache_n"] or timings["prompt_n"] != reply["tokens_evaluated"]:
        raise ValueError("prompt reused or incomplete")
    if timings["predicted_n"] != reply["tokens_predicted"]:
        raise ValueError("inconsistent generation count")
    for key in ("prompt_ms", "predicted_ms", "prompt_per_second", "predicted_per_second"):
        value = raw[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid server timing")
        timings[key] = value
    # b13559 omits both counters when nothing was drafted. Do not invent zeros.
    drafted = accepted = None
    if "draft_n" in raw or "draft_n_accepted" in raw:
        drafted = _count(raw.get("draft_n"))
        accepted = _count(raw.get("draft_n_accepted"))
        if accepted > drafted:
            raise ValueError("more accepted tokens than drafted")
    timings.update(draft_n=drafted, draft_n_accepted=accepted,
                   acceptance=accepted / drafted if drafted else None)
    return timings


def _request(case, lane, seed):
    return {
        "prompt": case.prompt, "id_slot": lane, "cache_prompt": False,
        "temperature": 0, "seed": seed, "n_predict": 72, "stream": False,
        "stop": ["```"],
    }


def _launch(post, barrier, body):
    barrier.wait(timeout=30)
    start = perf_counter()
    reply = post("/completion", body)
    return reply, start, perf_counter()


def _client_overlap(intervals):
    """Sweep half-open post() intervals; this does not establish server concurrency."""
    events = []
    for start, end in intervals:
        if start < end:
            events.extend(((start, 1), (end, -1)))
    active = peak = 0
    previous = overlap = 0.0
    for timestamp, change in sorted(events):  # End before start on ties.
        if active >= 2:
            overlap += timestamp - previous
        active += change
        peak = max(peak, active)
        previous = timestamp
    return {"max_concurrent_calls": peak, "at_least_two_s": overlap}


def run_panel(post, *, clients, rounds=2, seed=173):
    """Run synchronized waves. The caller supplies one fresh connection per post."""
    if type(clients) is not int or clients not in (1, 2, 4):
        raise ValueError("expected 1, 2 or 4 clients")
    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be positive")
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError("expected a fixed llama.cpp seed")
    tasks = []
    wave_seconds = []
    client_overlap = []
    with ThreadPoolExecutor(max_workers=clients) as pool:
        for turn in range(rounds):
            cases = [_case(seed, turn, lane) for lane in range(clients)]
            barrier = Barrier(clients)
            futures = [pool.submit(_launch, post, barrier, _request(case, lane, seed))
                       for lane, case in enumerate(cases)]
            results = [future.result() for future in futures]
            wave_seconds.append(max(r[2] for r in results) - min(r[1] for r in results))
            client_overlap.append(_client_overlap((start, end) for _, start, end in results))
            for lane, (reply, start, end) in enumerate(results):
                if reply["id_slot"] != lane or reply["stop"] is not True:
                    raise ValueError("unexpected slot or unfinished response")
                case = cases[lane]
                identity = json.dumps([turn, lane, case.prompt], separators=(",", ":"))
                content = reply["content"]
                grade = _grade(case, content, reply["stop_type"], reply["truncated"])
                timings = _timings(reply)
                tasks.append({
                    "round": turn, "lane": lane, "kind": case.kind,
                    "prompt_sha256": hashlib.sha256(identity.encode()).hexdigest(),
                    "wall_s": end - start, "timings": timings,
                    "stop_type": reply["stop_type"], "truncated": reply["truncated"],
                    "grade": grade, "solved": grade == "solved",
                    "useful": grade == "solved" and timings["predicted_n"] >= 20,
                    "answer_sha256": hashlib.sha256(content.encode()).hexdigest(),
                })
    wall = sum(wave_seconds)
    tokens = sum(t["timings"]["predicted_n"] for t in tasks)
    reported = [t["timings"] for t in tasks if t["timings"]["draft_n"] is not None]
    drafted = sum(t["draft_n"] for t in reported) if reported else None
    accepted = sum(t["draft_n_accepted"] for t in reported) if reported else None
    return {
        "clients": clients, "rounds": rounds, "seed": seed, "tasks": tasks,
        "wave_wall_s": wave_seconds, "wall_s": wall, "tokens_predicted": tokens,
        "wave_client_overlap": client_overlap,
        "tokens_per_second": tokens / wall if wall else None,
        "solves": sum(t["solved"] for t in tasks), "useful": sum(t["useful"] for t in tasks),
        "draft_reports": len(reported), "draft_n": drafted, "draft_n_accepted": accepted,
        "acceptance": accepted / drafted if drafted else None,
    }
