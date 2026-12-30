"""Reward and termination of CartPole-v1 as functions of predicted states.

Only the dynamics are learned, the reward is known. The planner calls `reward(s)` with a batch of
predicted states and gets `(rewards, is_terminal)`. It stops counting rewards once a sequence has
reached a terminal state.

These rewards only rank action sequences inside the planner. The returns we report are always
the real returns of the environment.
"""

import math

import torch

# An episode ends beyond these limits (same values as in Gymnasium)
X_MAX = 2.4                         # cart position [m]
THETA_MAX = 12 * 2 * math.pi / 360  # pole angle [rad], 12 degrees


class Reward:
    """Base class: the termination is the same for every reward, subclasses define `score`."""

    def __call__(self, s):
        """s: (N, 4) -> rewards (N,), is_terminal (N,). The planner calls this."""
        return self.score(s), self.is_terminal(s)

    def score(self, s):
        """How good each state is. s: (N, 4) -> (N,)."""
        raise NotImplementedError

    def is_terminal(self, s):
        """True where the episode is over. s: (N, 4) -> (N,) bool."""
        x, theta = s[:, 0], s[:, 2]
        return (x.abs() > X_MAX) | (theta.abs() > THETA_MAX)


class AliveReward(Reward):
    """The original reward, +1 for every step."""

    def score(self, s):
        return torch.ones_like(s[:, 0])


class ShapedReward(Reward):
    """+1 for every step, minus a penalty for a tilted pole and an off-centre cart.

    With the original reward, all sequences that survive the horizon get the same return and the
    planner cannot tell them apart. The penalty prefers an upright pole and a centred cart.

    The reward is 1 for an upright pole at the centre and, with the default weights, 0.5 at one
    limit and 0 at both. The weights should not add up to more than 1: a negative reward inside the
    limits could make falling early score better than staying up.
    """

    def __init__(self, theta_weight=0.5, x_weight=0.5):
        self.theta_weight = theta_weight
        self.x_weight = x_weight

    def score(self, s):
        x, theta = s[:, 0], s[:, 2]
        penalty = self.theta_weight * (theta / THETA_MAX) ** 2 + self.x_weight * (x / X_MAX) ** 2
        return 1 - penalty
