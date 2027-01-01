import json
import unittest
from threading import Barrier

from panel import _case, _client_overlap, run_panel


EDIT = '''    result = []
    for row in rows:
        if row['active']:
            result.append((row['id'], row['value_0'].strip()))
    return result
'''


def response(content=EDIT, slot=0, **timings):
    return {
        "content": content, "id_slot": slot, "stop": True, "stop_type": "word",
        "truncated": False, "tokens_predicted": 48, "tokens_evaluated": 120,
        "timings": {
            "prompt_n": 120, "cache_n": 0, "predicted_n": 48,
            "prompt_ms": 120, "predicted_ms": 480, "prompt_per_second": 1000,
            "predicted_per_second": 100, **timings,
        },
    }


def single(reply):
    return run_panel(lambda path, body: reply, clients=1, rounds=1)


class Panel(unittest.TestCase):
    def test_strict_whole_body(self):
        for content, grade in (
            (EDIT, "solved"),
            (EDIT.replace("value_0", "value"), "silent_miss"),
            (EDIT + "raise RuntimeError('private message')", "silent_miss"),
            ("    print('private message')\n" + EDIT, "silent_miss"),
            ("```python\n" + EDIT, "format"),
            (EDIT + "not valid Python!", "format"),
            ("", "format"),
        ):
            with self.subTest(grade=grade, content=content):
                result = single(response(content))
                self.assertEqual(result["tasks"][0]["grade"], grade)
                self.assertEqual(result["solves"], int(grade == "solved"))
                self.assertNotIn("private message", json.dumps(result))

    def test_complete_looking_prefix_is_not_a_solve(self):
        for fields, grade in (({"truncated": True}, "context_truncated"),
                              ({"stop_type": "limit"}, "length")):
            result = single(response() | fields)
            self.assertEqual(result["tasks"][0]["grade"], grade)
            self.assertEqual(result["solves"], 0)
            self.assertEqual(result["useful"], 0)

    def test_missing_and_zero_are_distinct(self):
        absent = single(response())
        zero = single(response(draft_n=0, draft_n_accepted=0))
        rejected = single(response(draft_n=9, draft_n_accepted=0))
        self.assertIsNone(absent["draft_n"])
        self.assertIsNone(absent["tasks"][0]["timings"]["draft_n_accepted"])
        self.assertEqual(zero["draft_n"], 0)
        self.assertIsNone(zero["acceptance"])
        self.assertEqual(rejected["acceptance"], 0)
        for invalid in (response(draft_n=2), response(draft_n=2, draft_n_accepted=3),
                        response(cache_n=5), response(slot=1)):
            with self.assertRaises(ValueError):
                single(invalid)

    def test_half_open_client_intervals(self):
        for intervals, peak, duration in (
            ([(4, 5), (1, 3), (3, 4), (2, 2)], 1, 0),
            ([(0, 5), (1, 3), (3, 5)], 2, 4),
            ([(1, 6), (0, 7), (2, 4), (2, 5)], 4, 5),
            ([(8, 10), (2, 5), (7, 9), (0, 4)], 2, 3),
        ):
            with self.subTest(intervals=intervals):
                self.assertEqual(_client_overlap(intervals), {
                    "max_concurrent_calls": peak, "at_least_two_s": duration,
                })

    def test_concurrent_distinct_and_reproducible(self):
        for clients in (2, 4):
            cases = {_case(173, turn, lane).prompt: (turn, lane, _case(173, turn, lane).answer)
                     for turn in range(2) for lane in range(clients)}
            self.assertEqual(len({case[2] for case in cases.values()}), clients * 2)
            runs = []
            digests = []
            for _ in range(2):
                waves = [Barrier(clients), Barrier(clients)]
                seen = {}

                def post(path, body):
                    turn, lane, answer = cases[body["prompt"]]
                    self.assertEqual(path, "/completion")
                    self.assertEqual(body["id_slot"], lane)
                    self.assertFalse(body["cache_prompt"])
                    self.assertEqual(body["temperature"], 0)
                    seen[turn, lane] = body
                    waves[turn].wait(timeout=5)  # Cannot pass with serial calls.
                    if lane == 0:
                        return response(answer, lane, draft_n=12, draft_n_accepted=6)
                    if lane == 1:
                        return response(answer, lane, draft_n=4, draft_n_accepted=0)
                    return response(answer, lane)

                result = run_panel(post, clients=clients)
                runs.append(seen)
                digests.append([t["prompt_sha256"] for t in result["tasks"]])
                self.assertEqual(len(set(digests[-1])), 2 * clients)
                self.assertEqual(len(result["wave_client_overlap"]), 2)
                for wave in result["wave_client_overlap"]:
                    self.assertEqual(wave["max_concurrent_calls"], clients)
                    self.assertGreater(wave["at_least_two_s"], 0)
                self.assertEqual(len(seen), 2 * clients)
                self.assertEqual(result["useful"], 2 * clients)
                self.assertEqual(result["tokens_predicted"], 96 * clients)
                self.assertEqual(result["acceptance"], 12 / 32)
                self.assertEqual(result["draft_reports"], 4)
                self.assertLess(result["wall_s"], sum(t["wall_s"] for t in result["tasks"]))
                self.assertNotIn("subtotal", json.dumps(result, allow_nan=False))
            self.assertEqual(runs[0], runs[1])
            self.assertEqual(digests[0], digests[1])
