import unittest
import csv
from pathlib import Path


try:
    import torch
    from mf_gtnnwr.no_video_development import ARM_NAMES, build_no_video_model
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "optional torch dependency is not installed")
class NoVideoModelChecks(unittest.TestCase):
    def test_no_video_dictionary_excludes_video_family(self):
        path = Path(__file__).resolve().parents[1] / "metadata" / "feature_dictionary_no_video.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 191)
        self.assertTrue(all("video" not in (row["feature_key"] + row["data_source"]).lower() for row in rows))

    def test_forward_is_finite_and_has_three_media_channels(self):
        torch.manual_seed(7)
        _, model = build_no_video_model(numeric_width=10)
        n = 9
        numeric = torch.randn(n, 10)
        sources = tuple(torch.randn(n, 48) for _ in range(3))
        mask = torch.ones(n, 3, dtype=torch.bool)
        baseline = torch.zeros(n, 1)
        distance = torch.rand(n, 1)
        lag = torch.rand(n, 1)
        perm = torch.stack([torch.randperm(n) for _ in ARM_NAMES])
        eta, delta, attention = model(
            numeric, sources, mask, baseline, distance, lag, permutation=perm,
        )
        self.assertEqual(tuple(eta.shape), (6, n))
        self.assertEqual(tuple(delta.shape), (6, n))
        self.assertEqual(tuple(attention.shape), (6, n, 3))
        self.assertTrue(torch.isfinite(eta).all())
        self.assertTrue(torch.isfinite(delta).all())

    def test_video_is_not_an_input_argument(self):
        _, model = build_no_video_model(numeric_width=10)
        self.assertFalse(any("video" in name.lower() for name, _ in model.named_parameters()))


if __name__ == "__main__":
    unittest.main()
