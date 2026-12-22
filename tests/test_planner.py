"""Unit tests for the MPC planner in src/mbrl/planner.py."""

from __future__ import annotations

import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml
from torch import nn

from mbrl.planner import (
    PlannerConfig,
    compute_alive_mask,
    predicted_returns,
    rollout_states,
    sample_action_sequences,
)

# Gymnasium CartPole-v1 failure thresholds.
CARTPOLE_X_THRESHOLD = 2.4
CARTPOLE_THETA_THRESHOLD = 12 * 2 * math.pi / 360

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def cartpole_reward_and_done(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute CartPole-v1 step rewards and termination flags for a state batch.

    TODO: Replace this helper with the real reward.py implementation once
    its function signature is finalized.

    Args:
        states: predicted CartPole states (x, x_dot, theta, theta_dot), (N, 4).

    Returns:
        Tuple of (rewards, is_terminal), each of shape (N,).
    """
    x = states[:, 0]
    theta = states[:, 2]
    is_terminal = (
        (x < -CARTPOLE_X_THRESHOLD)
        | (x > CARTPOLE_X_THRESHOLD)
        | (theta < -CARTPOLE_THETA_THRESHOLD)
        | (theta > CARTPOLE_THETA_THRESHOLD)
    )
    rewards = torch.ones_like(x)
    return rewards, is_terminal


class ConstantDeltaStubModel(nn.Module):
    """Small stub model predicting fixed state deltas that depend on action.

    Action 1 keeps the state near zero. Action 0 pushes the pole angle past
    the termination threshold.
    """

    def __init__(self, safe_action: int = 1, unsafe_theta_delta: float = 0.15) -> None:
        """Initialize the stub dynamics parameters.

        Args:
            safe_action: discrete action in {0, 1} that produces zero delta.
            unsafe_theta_delta: angle increment applied for the unsafe action.
        """
        super().__init__()
        self.safe_action = safe_action
        self.unsafe_theta_delta = unsafe_theta_delta
        self.call_count = 0
        self.batch_sizes: list[int] = []
        self.seen_eval_modes: list[bool] = []
        self.seen_no_grad: list[bool] = []

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Return synthetic state deltas Δs for a batch of transitions.

        Args:
            states: current states, (K, 4).
            actions: discrete actions in {0, 1}, (K,).

        Returns:
            State deltas Δs, (K, 4).
        """
        self.call_count += 1
        self.batch_sizes.append(int(states.shape[0]))
        self.seen_eval_modes.append(not self.training)
        self.seen_no_grad.append(not torch.is_grad_enabled())

        deltas = torch.zeros_like(states)
        is_unsafe = actions != self.safe_action
        deltas[is_unsafe, 2] = self.unsafe_theta_delta
        return deltas


def test_planner_config_loads_default_yaml() -> None:
    """Default experiment YAML parses cleanly into a PlannerConfig."""
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)

    config = PlannerConfig.from_dict(raw_config)

    assert config.planner_type == raw_config["planner"]["type"]
    assert config.horizon == raw_config["planner"]["horizon"]
    assert config.num_sequences == raw_config["planner"]["num_sequences"]
    assert config.cem_iterations == raw_config["planner"]["cem_iterations"]
    assert config.cem_elite_fraction == raw_config["planner"]["cem_elite_fraction"]
    assert config.seed == raw_config["seed"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"planner_type": "unknown"},
        {"horizon": 0},
        {"num_sequences": 0},
        {"cem_iterations": 0},
        {"cem_elite_fraction": 0.0},
        {"cem_elite_fraction": 1.5},
    ],
)
def test_planner_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    """Invalid hyperparameter values raise a ValueError."""
    params: dict[str, object] = {
        "planner_type": "random_shooting",
        "horizon": 10,
        "num_sequences": 20,
        "cem_iterations": 3,
        "cem_elite_fraction": 0.2,
        "seed": 0,
    }
    params.update(kwargs)

    with pytest.raises(ValueError):
        PlannerConfig(**params)  # type: ignore[arg-type]


def test_sample_action_sequences_shape_and_values() -> None:
    """Sampled action sequences have shape (K, H), dtype long, and values in {0, 1}."""
    rng = np.random.default_rng(7)
    probs = np.array([0.0, 0.5, 1.0, 0.5], dtype=np.float64)

    action_seqs = sample_action_sequences(
        num_sequences=25,
        horizon=4,
        probs=probs,
        rng=rng,
    )

    assert action_seqs.shape == (25, 4)
    assert action_seqs.dtype == torch.long
    assert set(action_seqs.unique().tolist()).issubset({0, 1})
    assert torch.all(action_seqs[:, 0] == 0)
    assert torch.all(action_seqs[:, 2] == 1)


def test_sample_action_sequences_rejects_mismatched_probs() -> None:
    """Mismatched probability vector length raises a ValueError."""
    rng = np.random.default_rng(0)
    probs = np.full(3, 0.5, dtype=np.float64)

    with pytest.raises(ValueError):
        sample_action_sequences(num_sequences=5, horizon=4, probs=probs, rng=rng)


def test_rollout_states_adds_deltas_in_batch() -> None:
    """Rollout accumulates predicted state deltas and calls the model once per step."""
    model = ConstantDeltaStubModel(safe_action=1, unsafe_theta_delta=0.1)
    start_states = torch.zeros((3, 4), dtype=torch.float32)
    action_seqs = torch.tensor(
        [
            [1, 1, 1],
            [0, 1, 0],
            [0, 0, 0],
        ],
        dtype=torch.long,
    )

    next_states = rollout_states(model, start_states, action_seqs)

    assert next_states.shape == (3, 3, 4)
    assert model.call_count == 3
    assert model.batch_sizes == [3, 3, 3]
    expected_thetas = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.1, 0.2],
            [0.1, 0.2, 0.3],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(next_states[:, :, 2], expected_thetas, atol=1e-6)


def test_compute_alive_mask_stays_false_after_termination() -> None:
    """A rollout stays masked out even if later states move back inside bounds."""
    is_terminal = torch.tensor(
        [
            [False, False, False, False],
            [False, True, False, False],
            [True, False, False, False],
        ],
        dtype=torch.bool,
    )

    alive_mask = compute_alive_mask(is_terminal)

    expected = torch.tensor(
        [
            [True, True, True, True],
            [True, False, False, False],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )
    assert alive_mask.shape == (3, 4)
    assert torch.equal(alive_mask, expected)


def test_predicted_returns_penalizes_early_fall_and_uses_eval_no_grad() -> None:
    """Rollouts that fall early score lower and always run in eval mode under no_grad."""
    model = ConstantDeltaStubModel(safe_action=1, unsafe_theta_delta=0.12)
    model.train()

    start_states = torch.zeros((3, 4), dtype=torch.float32)
    action_seqs = torch.tensor(
        [
            [1, 1, 1, 1, 1],  # Never falls: return 5.
            [1, 0, 0, 1, 1],  # Crosses 0.209 rad at step index 2: return 2.
            [0, 0, 1, 1, 1],  # Crosses 0.209 rad at step index 1: return 1.
        ],
        dtype=torch.long,
    )

    returns = predicted_returns(
        model, cartpole_reward_and_done, start_states, action_seqs
    )

    assert returns.shape == (3,)
    assert torch.allclose(returns, torch.tensor([5.0, 2.0, 1.0]))
    assert returns[2] < returns[1] < returns[0]
    assert all(model.seen_eval_modes)
    assert all(model.seen_no_grad)
    assert not model.training


def test_cartpole_termination_matches_gymnasium_on_random_states() -> None:
    """CartPole termination helper agrees with Gymnasium on random transitions.

    TODO: Point this test at src/mbrl/reward.py once reward.py is implemented.
    """
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(123)
    env.reset(seed=123)

    num_checked = 100
    num_terminated = 0

    try:
        for _ in range(num_checked):
            state = np.array(
                [
                    rng.uniform(-2.6, 2.6),
                    rng.uniform(-1.5, 1.5),
                    rng.uniform(-0.26, 0.26),
                    rng.uniform(-1.5, 1.5),
                ],
                dtype=np.float64,
            )
            action = int(rng.integers(0, 2))
            env.unwrapped.state = state
            env.unwrapped.steps_beyond_terminated = None
            next_obs, _, gym_terminated, _, _ = env.step(action)

            next_state_tensor = torch.as_tensor(
                next_obs, dtype=torch.float32
            ).unsqueeze(0)
            _, pred_terminated = cartpole_reward_and_done(next_state_tensor)

            assert bool(pred_terminated.item()) is bool(gym_terminated)
            num_terminated += int(gym_terminated)
    finally:
        env.close()

    # Confirm the random sample covered both surviving and terminal transitions.
    assert 0 < num_terminated < num_checked
