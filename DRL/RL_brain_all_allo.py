"""Approximate DQN adapter for the missing single-agent implementation."""

from RL_brain import MADQN


class DQN(MADQN):
    """Use the available MADQN implementation for the optional single-agent path."""

    def __init__(self, n_features, n_actions):
        super().__init__(n_features, n_actions, 1)

    def step(self, action, In_bitrate, bitrate, rb_index=None):
        return super().step(
            action, In_bitrate, bitrate, 0.0, rb_index
        )

    def step_test(self, action, In_bitrate, bitrate, rb_index=None):
        return super().step_test(
            action, In_bitrate, bitrate, 0.0, rb_index
        )

    def learn(self):
        return super().learn(0.0)
