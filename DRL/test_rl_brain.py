import unittest

import numpy as np

from RL_brain import (
    MADQN,
    build_observation,
    build_q_targets,
    jain_index,
    rate_for_action,
)
from PF_algorithm import PF_alg
from MASR import MASR_SCMA


class BuildQTargetsTests(unittest.TestCase):
    def test_only_selected_action_target_is_updated(self):
        q_values = np.array([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
        next_q_values = np.array([[4.0, 7.0, 6.0], [8.0, 5.0, 9.0]])
        action_indices = np.array([1, 2])
        rewards = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, -1.0]])

        targets = build_q_targets(
            q_values, next_q_values, action_indices, rewards, gamma=0.5
        )

        np.testing.assert_allclose(
            targets,
            np.array([[10.0, 5.5, 30.0], [1.0, 2.0, 3.5]]),
        )

    def test_multi_user_action_updates_each_selected_user_value(self):
        q_values = np.array([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
        next_q_values = np.array([[4.0, 7.0, 6.0], [8.0, 5.0, 9.0]])
        action_masks = np.array([[1, 1, 0], [0, 0, 1]])
        rewards = np.array([[2.0, 3.0, 0.0], [0.0, 0.0, -1.0]])

        targets = build_q_targets(
            q_values, next_q_values, action_masks, rewards, gamma=0.5
        )

        np.testing.assert_allclose(
            targets,
            np.array([[5.5, 6.5, 30.0], [1.0, 2.0, 3.5]]),
        )


class ProportionalFairTests(unittest.TestCase):
    def test_schedules_each_rb_by_rate_over_average(self):
        scheduler = PF_alg()
        scheduler.Arate = np.array([1000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        rates = np.array([
            [100.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [100.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [100.0, 0.0, 3.0, 0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0, 4.0, 0.0, 0.0],
        ])

        selected_users = scheduler.PF_update(rates)

        self.assertEqual(selected_users, [1, 1, 2, 3])
        np.testing.assert_allclose(scheduler.Arate, [900.0, 0.15, 0.3, 0.4, 0, 0])


class PerResourceBlockTests(unittest.TestCase):
    def test_observation_flattens_each_rb_before_average_rates(self):
        channel_rates = np.arange(24, dtype=float).reshape(4, 6)
        average_rates = np.arange(6, dtype=float) + 30

        observation = build_observation(channel_rates, average_rates)

        self.assertEqual(observation.shape, (30,))
        np.testing.assert_array_equal(observation[:24], channel_rates.reshape(-1))
        np.testing.assert_array_equal(observation[24:], average_rates)

    def test_action_rate_uses_selected_rb_or_sums_across_rbs(self):
        rates = np.array([[1.0, 2.0], [3.0, 4.0]])

        self.assertEqual(rate_for_action(rates, 1, rb_index=0), 2.0)
        self.assertEqual(rate_for_action(rates, 1), 6.0)

    def test_masr_respects_per_rb_and_per_user_allocation_limits(self):
        scheduler = MASR_SCMA()
        rates = np.arange(1, 25, dtype=float).reshape(4, 6)

        allocation = scheduler.MASR_update(rates, max_row=2, max_col=2)

        self.assertTrue(np.all(allocation.sum(axis=1) <= 2))
        self.assertTrue(np.all(allocation.sum(axis=0) <= 2))
        self.assertTrue(np.all(np.isfinite(scheduler.Arate)))


class RewardTests(unittest.TestCase):
    def test_reward_uses_instantaneous_rate_and_next_jain_fairness(self):
        agent = object.__new__(MADQN)
        rates = np.array([[0.5, 2.0], [1.0, 3.0]])
        average_rates = np.array([4.0, 1.0])
        next_average = 0.9 * average_rates
        next_average[1] += rates[0, 1] / 10
        expected = rates[0, 1] + 5 * jain_index(next_average)

        reward = agent.cal_reward(
            1, rates, average_rates, 5, rb_index=0
        )

        self.assertAlmostEqual(reward[1], expected)
        self.assertEqual(reward[0], 0.0)

    def test_multi_user_action_rewards_every_allocated_user(self):
        agent = object.__new__(MADQN)
        rates = np.array([[0.5, 2.0], [1.0, 3.0]])
        average_rates = np.array([4.0, 1.0])
        selected_users = np.array([1, 1], dtype=bool)
        next_average = 0.9 * average_rates
        next_average += rates[0] * selected_users / 10
        fairness_index = jain_index(next_average)
        expected = rates[0] + 5 * fairness_index

        reward = agent.cal_reward(
            selected_users.astype(int),
            rates,
            average_rates,
            5,
            rb_index=0,
            fairness_index=fairness_index,
        )

        np.testing.assert_allclose(reward, expected)
