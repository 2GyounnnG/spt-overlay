from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from overlay import (FitStatus, SpotCounts, count_neighbours, cut_seam, extrapolation_step,
                     fraction_within_quarter, overlay_movie, prediction_weights,
                     three_term_weights, two_term_weights)
from overlay.build import gnu_command


class OverlayTests(unittest.TestCase):
    def test_equation_one_and_two(self):
        movie = SpotCounts(40, 20)
        copy = SpotCounts(60, 90)
        self.assertEqual(extrapolation_step(movie.mean, movie.mean, copy.mean), .5)
        self.assertEqual(two_term_weights(movie, copy), (1.5 / 40, -.5 / 60))
        with self.assertRaises(ValueError):
            two_term_weights(movie, movie)

    def test_equation_three_uses_recorded_neighbours(self):
        recorded = SpotCounts(50, 60)
        padded = SpotCounts(40, 20)
        summed = SpotCounts(60, 90)
        np.testing.assert_allclose(
            three_term_weights(recorded, padded, summed), [1 / 50, 1.2 / 40, -1.2 / 60]
        )

    def test_seam_preserves_both_historical_conventions(self):
        frames = np.arange(6).reshape(6, 1, 1)
        np.testing.assert_array_equal(overlay_movie(frames, 2).ravel(), [2, 4, 6, 8, 4, 6])
        links = np.array([1, 2, 3, 4, 5, -1])
        offsets = np.arange(7)
        np.testing.assert_array_equal(cut_seam(links, offsets, 2), [1, 2, 3, -1, 5, -1])
        np.testing.assert_array_equal(
            cut_seam(links, offsets, 2, cut_following=True), [1, 2, 3, -1, -1, -1]
        )

    def test_count_boundary(self):
        frames = [np.array([[0, 0], [1, 0], [3, 0]]), np.array([[1, 0]])]
        self.assertEqual(count_neighbours(frames, 1), SpotCounts(4, 0))
        self.assertEqual(count_neighbours(frames, 1, inclusive=True), SpotCounts(4, 2))

    def test_prediction_warns_outside_observed_range(self):
        with self.assertWarnsRegex(RuntimeWarning, "extrapolation"):
            prediction_weights(SpotCounts(10, 10), SpotCounts(20, 40), target_neighbours=3)

    def test_failed_fit_cannot_contribute_any_successes(self):
        good = FitStatus(True, True, False, "")
        no_convergence = FitStatus(False, True, False, "")
        saddle = FitStatus(True, False, False, "")
        boundary = FitStatus(True, True, True, "")
        self.assertEqual(fraction_within_quarter(np.ones((4, 4)), np.zeros((4, 4)),
                                                 [good, no_convergence, saddle, boundary]), .25)

    def test_gnu_poisson_seed(self):
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "poisson-probe"
            subprocess.run([*gnu_command(), "-std=c++17",
                            str(here.parent / "overlay/cpp/poisson_probe.cpp"),
                            "-o", str(executable)], check=True)
            result = subprocess.check_output([executable], text=True)
        self.assertEqual(result.split(), (here / "poisson_gnu.txt").read_text().split(),
                         "The fixed-seed fixture requires GNU g++ with libstdc++.")

    def test_seeded_end_to_end(self):
        from examples.quickstart import run

        _, recorded, corrected, counts = run(7304)
        self.assertTrue(recorded.status.usable)
        self.assertTrue(corrected.status.usable)
        np.testing.assert_allclose(recorded.estimates, [15.0814, 5.6818, .1073, .2736],
                                   rtol=.002, atol=.00006)
        np.testing.assert_allclose(corrected.estimates, [12.1488, 4.3717, .0988, .2646],
                                   rtol=.002, atol=.00006)
        self.assertGreater(counts[2].spots, counts[1].spots)


if __name__ == "__main__":
    unittest.main()
