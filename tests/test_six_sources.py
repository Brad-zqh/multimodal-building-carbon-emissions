import csv
from pathlib import Path
import unittest
import numpy as np
from mf_gtnnwr.allocation import potential_savings, reallocate, retrofit_plans
from mf_gtnnwr.evaluation import score_window, score_windows, screen_by_area
from mf_gtnnwr.packets import synthetic_packet, validate_packet, WIDTHS, ARMS


class AlignedInputs(unittest.TestCase):
    def test_dictionary_order(self):
        path = (
            Path(__file__).resolve().parents[1] / "metadata" / "six_source_features.csv"
        )
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), sum(WIDTHS))
        self.assertEqual(
            [r["code"] for r in rows],
            [f"s{i}[:,{j}]" for i, n in enumerate(WIDTHS) for j in range(n)],
        )
        self.assertEqual(len(ARMS), 10)

    def test_packet(self):
        z = synthetic_packet()
        self.assertEqual(validate_packet(z), 192)
        self.assertTrue((~z["eff"][192]).all())

    def test_leakage(self):
        for key, ix, value in [
            ("target", 0, np.nan),
            ("unit_id", -1, 0),
            ("yr", -1, 2000),
            ("refs", 3, 192),
            ("area", 0, 0),
        ]:
            z = synthetic_packet()
            z[key][ix] = value
            with self.assertRaises(ValueError):
                validate_packet(z)

    def test_shuffle(self):
        z = synthetic_packet()
        z["shuf"][0, [0, -1]] = z["shuf"][0, [-1, 0]]
        with self.assertRaises(ValueError):
            validate_packet(z)
        z = synthetic_packet()
        i, j = [np.flatnonzero(z["eff"][:192, 0] == w)[0] for w in (True, False)]
        z["shuf"][0, [i, j]] = z["shuf"][0, [j, i]]
        with self.assertRaises(ValueError):
            validate_packet(z)


class Scores(unittest.TestCase):
    def test_ranking(self):
        y = np.arange(11.0)
        s = score_window(y, y[::-1])
        self.assertEqual(s["recall"], 0.0)
        self.assertEqual(s["tail_MAE"], 9.0)
        self.assertEqual(s["R2"], -3.0)
        self.assertEqual(score_window(y, y)["recall"], 100.0)
        self.assertTrue(np.isnan(score_window([1, 1], [1, 1])["R2"]))

    def test_window_weighting(self):
        scores, avg = score_windows([1, 2, 1, 2, 3], [1, 2, 3, 4, 5], [0, 0, 1, 1, 1])
        self.assertEqual(avg["MAE"], 1.0)
        self.assertEqual(len(scores), 2)

    def test_screen(self):
        x = screen_by_area(
            [1, 2, 6, 7],
            [1, 2, 6, 7],
            [1] * 4,
            ["a", "a", "b", "b"],
            [1, 2, 3, 4],
            0.25,
        )
        self.assertEqual(x["covered_pct"], 43.75)
        self.assertEqual(x["use_mix_reference_pct"], 40.625)
        self.assertAlmostEqual(x["composition_pp"] + x["within_use_pp"], 43.75 - 25)

    def test_tie_order_and_fraction(self):
        x = screen_by_area([5, 6], [1, 1], [2, 2], ["a", "a"], ["b", "a"], 0.25)
        np.testing.assert_equal(x["area_selected"], [0.0, 1.0])


class Allocation(unittest.TestCase):
    def setUp(self):
        self.y = np.array([9, 6, 4, 3, 5, 8, 10, 2])
        self.a = np.array([5, 2, 5, 6, 7, 5, 8, 4])
        self.q = np.repeat([1, 2, 3, 4], 2)
        self.inc = np.array([2, 3, 4, 5, 6, 7, 8, 9])
        self.uid = np.arange(len(self.a))

    def test_invariants(self):
        p = retrofit_plans(
            self.a, self.y, self.inc, self.q, self.uid, 0.3, minimum_q1=0.96
        )
        for v in p.values():
            self.assertAlmostEqual(v.sum(), self.a.sum() * 0.3)
            self.assertTrue(((v >= 0) & (v <= self.a)).all())
        self.assertGreaterEqual(
            p["minimum_q1"][self.q == 1].sum(),
            0.96 * self.a[self.q == 1].sum() - 1.0e-9,
        )
        np.testing.assert_allclose(
            np.bincount(self.q, weights=p["mixed"]),
            np.bincount(self.q, weights=p["quartile"]),
        )
        z = {k: potential_savings(self.a, self.y, v).sum() for k, v in p.items()}
        self.assertGreaterEqual(z["quartile"] + 1.0e-9, z["mixed"])
        self.assertGreaterEqual(z["carbon_first"] + 1.0e-9, max(z.values()))

    def test_explicit_groups(self):
        v = reallocate(
            [1, 1, 1, 1],
            [1, 3, 4, 2],
            ["a", "b", "c", "d"],
            ["e", "e", "f", "f"],
            [1, 0, 0, 1],
        )
        np.testing.assert_array_equal(v, [0.0, 1.0, 1.0, 0.0])

    def test_identity(self):
        v = reallocate(self.a, self.y, self.uid, self.uid, self.a * 0.2)
        np.testing.assert_allclose(v, self.a * 0.2)

    def test_rates(self):
        np.testing.assert_allclose(
            potential_savings([10, 20], [100, 300], [5, 10], [0.2, 0.1]), [10, 15]
        )
        with self.assertRaises(ValueError):
            potential_savings([10], [100], [11])
        with self.assertRaises(ValueError):
            retrofit_plans(
                self.a, self.y, self.inc, self.q, self.uid, 0.1, minimum_q1=1.0
            )

    def test_zero_area(self):
        p = retrofit_plans(self.a, self.y, self.inc, self.q, self.uid, share=0)
        for a in p.values():
            np.testing.assert_allclose(a, 0)


if __name__ == "__main__":
    unittest.main()
