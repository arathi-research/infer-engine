import copy
import unittest

import deep256_bandwidth as bandwidth


def arm():
    return {
        "version": 1, "copy_bytes": 64 * 1024 * 1024,
        "guard_bytes_per_side": 4096, "warmups": 8, "copies_per_sample": 8,
        "time_unit": "ms", "pattern": "mix32-v1", "samples": [2.0] * 12,
        "validation": {
            "source_bytes": 64 * 1024 * 1024, "destination_bytes": 64 * 1024 * 1024,
            "source_guard_bytes": 8192, "destination_guard_bytes": 8192,
            "source_mismatches": 0, "destination_mismatches": 0,
            "source_guard_mismatches": 0, "destination_guard_mismatches": 0,
        },
    }


def frame():
    return {"bandwidth": {"before": arm(), "after": arm()}}


class BandwidthTests(unittest.TestCase):
    def test_rates_and_drift(self):
        data = frame()
        data["bandwidth"]["after"]["samples"] = [4.0] * 12
        result = bandwidth.score(data)
        self.assertAlmostEqual(result["before"]["median_read_write_gb_s"], 536.870912)
        self.assertAlmostEqual(result["after"]["median_read_write_gb_s"], 268.435456)
        self.assertAlmostEqual(result["median_drift_fraction"], -0.5)
        self.assertEqual(result["bandwidth_unit"], "decimal GB/s")

    def test_invalid_witnesses(self):
        for field in ("source_mismatches", "destination_mismatches", "source_guard_mismatches", "destination_guard_mismatches"):
            data = frame()
            data["bandwidth"]["after"]["validation"][field] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                bandwidth.score(data)
        for field, value in (("time_unit", "us"), ("copy_bytes", 64000000),
                             ("pattern", "other"), ("warmups", True), ("copies_per_sample", 7)):
            data = frame()
            data["bandwidth"]["before"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                bandwidth.score(data)

    def test_invalid_samples_and_schema(self):
        for samples in ([1.0] * 11, [0.0] * 12, [float("nan")] * 12,
                        [float("inf")] * 12, [True] * 12, ["2"] * 12):
            data = frame()
            data["bandwidth"]["before"]["samples"] = samples
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                bandwidth.score(data)
        data = frame()
        del data["bandwidth"]["after"]
        with self.assertRaises(ValueError):
            bandwidth.score(data)
        data = copy.deepcopy(frame())
        data["bandwidth"]["after"]["validation"]["source_bytes"] -= 1
        with self.assertRaises(ValueError):
            bandwidth.score(data)

    def test_projection(self):
        for n in (512, 8192):
            result = bandwidth.projection(n, 100.0)
            self.assertEqual(result["weight_bytes"], n * 2176)
            self.assertEqual(result["input_bytes"], 13824)
            self.assertEqual(result["output_bytes"], 24 * n)
            self.assertAlmostEqual(result["effective_weight_gb_s"], n * 2176 / 100000)
        for n, duration in ((513, 1), (True, 1), (512, 0), (512, float("nan")), (512, True)):
            with self.subTest(n=n, duration=duration), self.assertRaises(ValueError):
                bandwidth.projection(n, duration)


if __name__ == "__main__":
    unittest.main()
