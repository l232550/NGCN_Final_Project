import random
import unittest

import numpy as np

from maze_env import DOPPLER_HZ, Maze, timeRB, _jakes_correlation


class RayleighChannelTests(unittest.TestCase):
    def test_user_positions_follow_the_run_seed(self):
        random.seed(23)
        first_environment = Maze()
        random.seed(23)
        second_environment = Maze()

        np.testing.assert_array_equal(
            first_environment.r_init, second_environment.r_init
        )

    def test_reset_reproduces_the_same_channel_trace(self):
        environment = Maze()
        distances = np.full(environment.NumUE, 0.25)
        directions = np.zeros(environment.NumUE)

        environment.reset_channel(23)
        initial_channel = environment._fading.copy()
        first_rates = environment.In_bitrate_cal(distances)
        self.assertEqual(
            np.asarray(first_rates).shape,
            (environment.NumRB, environment.NumUE),
        )
        environment.Dis_update(distances, directions)
        next_channel = environment._fading.copy()

        environment.reset_channel(23)

        np.testing.assert_array_equal(environment._fading, initial_channel)
        np.testing.assert_allclose(environment.In_bitrate_cal(distances), first_rates)
        environment.Dis_update(distances, directions)
        np.testing.assert_array_equal(environment._fading, next_channel)

    def test_rayleigh_fading_has_expected_one_slot_correlation(self):
        environment = Maze()
        environment.reset_channel(7)
        samples = []

        for _ in range(6000):
            samples.append(environment._fading[0, 0])
            environment._advance_channel()

        samples = np.asarray(samples)
        measured_correlation = np.mean(
            samples[1:] * np.conjugate(samples[:-1])
        ) / np.mean(np.abs(samples[:-1]) ** 2)
        expected_correlation = _jakes_correlation(DOPPLER_HZ, timeRB)

        self.assertAlmostEqual(
            measured_correlation.real, expected_correlation, delta=0.02
        )
        self.assertAlmostEqual(measured_correlation.imag, 0.0, delta=0.02)
        self.assertAlmostEqual(np.mean(np.abs(samples) ** 2), 1.0, delta=0.15)

    def test_single_user_allocation_matches_the_isolated_rb_rate(self):
        environment = Maze()
        environment.reset_channel(31)
        distances = np.full(environment.NumUE, 0.25)
        allocation = np.zeros((environment.NumRB, environment.NumUE), dtype=int)
        for rb_index in range(environment.NumRB):
            allocation[rb_index, rb_index] = 1

        isolated_rates = np.asarray(environment.In_bitrate_cal(distances))
        allocated_rates = environment.allocated_bitrate_cal(distances, allocation)

        np.testing.assert_allclose(
            allocated_rates[allocation.astype(bool)],
            isolated_rates[allocation.astype(bool)],
        )
        self.assertTrue(np.all(allocated_rates[~allocation.astype(bool)] == 0))

    def test_sic_interference_only_reduces_the_stronger_users_rate(self):
        environment = Maze()
        environment.reset_channel(37)
        distances = np.full(environment.NumUE, 0.25)
        environment._fading.fill(1.0 + 0.0j)
        environment._fading[0, 0] = 0.5 + 0.0j
        allocation = np.zeros((environment.NumRB, environment.NumUE), dtype=int)
        allocation[0, :2] = 1

        isolated_rates = np.asarray(environment.In_bitrate_cal(distances))
        allocated_rates = environment.allocated_bitrate_cal(distances, allocation)

        self.assertAlmostEqual(allocated_rates[0, 0], isolated_rates[0, 0])
        self.assertLess(allocated_rates[0, 1], isolated_rates[0, 1])


if __name__ == "__main__":
    unittest.main()
