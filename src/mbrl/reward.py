"""Reward and termination of CartPole-v1 as functions of predicted states.

Only the dynamics are learned, the reward is known. The planner calls `reward_fn(s)` with a batch
of predicted states and gets `(rewards, is_terminal)`. It stops counting rewards once a sequence
has reached a terminal state.

These rewards only rank action sequences inside the planner. The returns we report are always
the real returns of the environment.
"""

import math

import torch

# An episode ends beyond these limits (same values as in Gymnasium)
X_MAX = 2.4                         # cart position [m]
THETA_MAX = 12 * 2 * math.pi / 360  # pole angle [rad], 12 degrees


def is_terminal(s):
    """True where the episode is over. s: (N, 4) -> (N,) bool."""
    x, theta = s[:, 0], s[:, 2]
    return (x.abs() > X_MAX) | (theta.abs() > THETA_MAX)


def alive_reward(s):
    """The original reward, +1 for every step. s: (N, 4) -> rewards (N,), is_terminal (N,)."""
    return torch.ones_like(s[:, 0]), is_terminal(s)


def shaped_reward(s):
    """+1 for every step, minus a penalty for a tilted pole and an off-centre cart.

    s: (N, 4) -> rewards (N,), is_terminal (N,)

    With the original reward, all sequences that survive the horizon get the same return and the
    planner cannot tell them apart. The penalty prefers an upright pole and a centred cart.

    The reward is 1 for an upright pole at the centre, 0.5 at one limit and 0 at both. It is never
    negative inside the limits, otherwise falling early could score better than staying up.
    """
    x, theta = s[:, 0], s[:, 2]
    penalty = 0.5 * (theta / THETA_MAX) ** 2 + 0.5 * (x / X_MAX) ** 2
    return 1 - penalty, is_terminal(s)
