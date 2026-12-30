"""Unit, integration, and true-dynamics tests for src/mbrl/planner.py."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml
from torch import nn

from mbrl.model import DynamicsModel
from mbrl.planner import (
    MPCPlanner,
    PlannerConfig,
    RewardFn,
    compute_alive_mask,
    plan_action,
    predicted_returns,
    refit_elite_probs,
    rollout_states,
    sample_action_sequences,
    select_best_first_action,
)
from mbrl.reward import alive_reward, is_terminal, shaped_reward

# Gymnasium CartPole-v1 physical constants for exact dynamics testing.
CARTPOLE_GRAVITY = 9.8
CARTPOLE_MASSCART = 1.0
CARTPOLE_MASSPOLE = 0.1
CARTPOLE_TOTAL_MASS = CARTPOLE_MASSCART + CARTPOLE_MASSPOLE
CARTPOLE_HALF_LENGTH = 0.5
CARTPOLE_POLEMASS_LENGTH = CARTPOLE_MASSPOLE * CARTPOLE_HALF_LENGTH
CARTPOLE_FORCE_MAG = 10.0
CARTPOLE_TAU = 0.02

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


class ConstantDeltaStubModel(nn.Module):
    """Stub model where safe_action gives Δs = 0 and the other increases theta."""

    def __init__(self, safe_action: int = 1, unsafe_theta_delta: float = 0.15) -> None:
        super().__init__()
        self.safe_action = safe_action
        self.unsafe_theta_delta = unsafe_theta_delta
        self.call_count = 0
        self.batch_sizes: list[int] = []
        self.seen_eval_modes: list[bool] = []
        self.seen_no_grad: list[bool] = []

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        self.batch_sizes.append(int(states.shape[0]))
        self.seen_eval_modes.append(not self.training)
        self.seen_no_grad.append(not torch.is_grad_enabled())

        deltas = torch.zeros_like(states)
        is_unsafe = actions != self.safe_action
        deltas[is_unsafe, 2] = self.unsafe_theta_delta
        return deltas


class TrueCartPoleDynamicsModel(nn.Module):
    """Exact vectorized CartPole-v1 Euler dynamics returning Δs = s' - s.

    Isolates planner bugs from learned-model error (Chua et al., 2018).
    """

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        _, x_dot, theta, theta_dot = (
            states[:, 0],
            states[:, 1],
            states[:, 2],
            states[:, 3],
        )
        force = torch.where(actions == 1, CARTPOLE_FORCE_MAG, -CARTPOLE_FORCE_MAG)
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)

        temp = (
            force + CARTPOLE_POLEMASS_LENGTH * theta_dot.square() * sin_theta
        ) / CARTPOLE_TOTAL_MASS
        theta_acc = (CARTPOLE_GRAVITY * sin_theta - cos_theta * temp) / (
            CARTPOLE_HALF_LENGTH
            * (4.0 / 3.0 - CARTPOLE_MASSPOLE * cos_theta.square() / CARTPOLE_TOTAL_MASS)
        )
        x_acc = (
            temp
            - CARTPOLE_POLEMASS_LENGTH * theta_acc * cos_theta / CARTPOLE_TOTAL_MASS
        )

        return torch.stack(
            [
                CARTPOLE_TAU * x_dot,
                CARTPOLE_TAU * x_acc,
                CARTPOLE_TAU * theta_dot,
                CARTPOLE_TAU * theta_acc,
            ],
            dim=-1,
        )


def make_test_config(
    planner_type: str = "random_shooting",
    horizon: int = 10,
    num_sequences: int = 32,
    cem_iterations: int = 3,
    cem_elite_fraction: float = 0.2,
    seed: int = 0,
) -> PlannerConfig:
    return PlannerConfig(
        planner_type=planner_type,
        horizon=horizon,
        num_sequences=num_sequences,
        cem_iterations=cem_iterations,
        cem_elite_fraction=cem_elite_fraction,
        seed=seed,
    )


def test_planner_config_loads_default_yaml() -> None:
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
    rng = np.random.default_rng(0)
    probs = np.full(3, 0.5, dtype=np.float64)

    with pytest.raises(ValueError):
        sample_action_sequences(num_sequences=5, horizon=4, probs=probs, rng=rng)


def test_rollout_states_adds_deltas_in_batch() -> None:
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
    is_terminal_flags = torch.tensor(
        [
            [False, False, False, False],
            [False, True, False, False],
            [True, False, False, False],
        ],
        dtype=torch.bool,
    )

    alive_mask = compute_alive_mask(is_terminal_flags)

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
    model = ConstantDeltaStubModel(safe_action=1, unsafe_theta_delta=0.12)
    model.train()

    start_states = torch.zeros((3, 4), dtype=torch.float32)
    action_seqs = torch.tensor(
        [
            [1, 1, 1, 1, 1],  # Stays inside bounds: return 5.
            [1, 0, 0, 1, 1],  # Crosses 0.209 rad at step 2: return 2.
            [0, 0, 1, 1, 1],  # Crosses 0.209 rad at step 1: return 1.
        ],
        dtype=torch.long,
    )

    returns = predicted_returns(model, alive_reward, start_states, action_seqs)

    assert returns.shape == (3,)
    assert torch.allclose(returns, torch.tensor([5.0, 2.0, 1.0]))
    assert returns[2] < returns[1] < returns[0]
    assert all(model.seen_eval_modes)
    assert all(model.seen_no_grad)
    assert not model.training


def test_reward_termination_matches_gymnasium_on_random_states() -> None:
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
            _, alive_terminated = alive_reward(next_state_tensor)
            shaped_r, shaped_terminated = shaped_reward(next_state_tensor)
            direct_terminated = is_terminal(next_state_tensor)

            assert bool(alive_terminated.item()) is bool(gym_terminated)
            assert bool(shaped_terminated.item()) is bool(gym_terminated)
            assert bool(direct_terminated.item()) is bool(gym_terminated)
            if not gym_terminated:
                assert 0.0 <= float(shaped_r.item()) <= 1.0
            num_terminated += int(gym_terminated)
    finally:
        env.close()

    # Check that the sample covered both surviving and terminal transitions.
    assert 0 < num_terminated < num_checked


def test_refit_elite_probs_shape_and_elite_mean() -> None:
    action_seqs = torch.tensor(
        [
            [1, 0, 1],
            [1, 0, 0],
            [0, 1, 0],
            [0, 1, 1],
        ],
        dtype=torch.long,
    )
    returns = torch.tensor([10.0, 9.0, 1.0, 0.0], dtype=torch.float32)

    probs = refit_elite_probs(action_seqs, returns, elite_fraction=0.5)

    assert probs.shape == (3,)
    assert np.allclose(probs, np.array([1.0, 0.0, 0.5]))


def test_select_best_first_action_picks_max_and_breaks_ties() -> None:
    action_seqs = torch.tensor([[0, 0], [1, 1], [0, 1]], dtype=torch.long)
    unique_returns = torch.tensor([1.0, 5.0, 2.0])
    assert select_best_first_action(action_seqs, unique_returns) == 1

    tied_returns = torch.tensor([5.0, 5.0, 5.0])
    assert select_best_first_action(action_seqs, tied_returns) == 0


def test_random_shooting_returns_valid_action() -> None:
    model = ConstantDeltaStubModel(safe_action=1)
    config = make_test_config(planner_type="random_shooting", seed=3)
    rng = np.random.default_rng(config.seed)
    state = np.zeros(4, dtype=np.float32)

    action = plan_action(state, model, alive_reward, config, rng)

    assert type(action) is int
    assert action in {0, 1}


def test_cem_returns_valid_action() -> None:
    model = ConstantDeltaStubModel(safe_action=1)
    config = make_test_config(planner_type="cem", seed=3)
    rng = np.random.default_rng(config.seed)
    state = np.zeros(4, dtype=np.float32)

    action = plan_action(state, model, alive_reward, config, rng)

    assert type(action) is int
    assert action in {0, 1}


@pytest.mark.parametrize("planner_type", ["random_shooting", "cem"])
def test_same_seed_and_state_give_same_action(planner_type: str) -> None:
    model = ConstantDeltaStubModel(safe_action=1, unsafe_theta_delta=0.05)
    config = make_test_config(planner_type=planner_type, seed=42)
    state = np.array([0.1, -0.2, 0.05, 0.03], dtype=np.float32)

    planner_a = MPCPlanner(model, alive_reward, config)
    planner_b = MPCPlanner(model, alive_reward, config)

    actions_a = [planner_a.select_action(state) for _ in range(5)]
    actions_b = [planner_b.select_action(state) for _ in range(5)]

    assert actions_a == actions_b


@pytest.mark.parametrize("planner_type", ["random_shooting", "cem"])
@pytest.mark.parametrize("safe_action", [0, 1])
def test_planner_chooses_safe_action_on_stub_dynamics(
    planner_type: str,
    safe_action: int,
) -> None:
    # Any single unsafe step pushes theta past the 12-degree limit.
    model = ConstantDeltaStubModel(safe_action=safe_action, unsafe_theta_delta=0.25)
    config = make_test_config(
        planner_type=planner_type,
        horizon=6,
        num_sequences=64,
        cem_iterations=3,
        cem_elite_fraction=0.25,
        seed=0,
    )
    planner = MPCPlanner(model, alive_reward, config)
    state = np.zeros(4, dtype=np.float32)

    action = planner.select_action(state)

    assert action == safe_action


def test_mpc_planner_from_config_runs_with_default_yaml() -> None:
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)

    model = ConstantDeltaStubModel(safe_action=1)
    planner = MPCPlanner.from_config(raw_config, model, alive_reward)
    action = planner.select_action(np.zeros(4, dtype=np.float32))

    assert type(action) is int
    assert action in {0, 1}


@pytest.mark.parametrize("planner_type", ["random_shooting", "cem"])
@pytest.mark.parametrize("reward_fn", [alive_reward, shaped_reward])
def test_planner_integrates_with_dynamics_model_and_reward_fns(
    planner_type: str,
    reward_fn: RewardFn,
) -> None:
    torch.manual_seed(0)
    model = DynamicsModel(hidden_sizes=[256, 256])
    model.train()
    config = make_test_config(planner_type=planner_type, horizon=6, num_sequences=16)
    planner = MPCPlanner(model, reward_fn, config)
    state = np.array([0.05, -0.1, 0.02, 0.01], dtype=np.float32)

    action = planner.select_action(state)

    assert type(action) is int
    assert action in {0, 1}
    assert not model.training


@pytest.mark.slow
@pytest.mark.parametrize(
    ("planner_type", "num_sequences", "reward_fn"),
    [
        ("random_shooting", 500, alive_reward),
        ("cem", 150, alive_reward),
        ("cem", 150, shaped_reward),
    ],
)
def test_planner_keeps_pole_up_with_true_cartpole_dynamics(
    planner_type: str,
    num_sequences: int,
    reward_fn: RewardFn,
) -> None:
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=0)
    true_model = TrueCartPoleDynamicsModel()
    config = PlannerConfig(
        planner_type=planner_type,
        horizon=20,
        num_sequences=num_sequences,
        cem_iterations=5,
        cem_elite_fraction=0.1,
        seed=0,
    )
    planner = MPCPlanner(true_model, reward_fn, config)

    episode_return = 0.0
    is_done = False

    try:
        while not is_done:
            action = planner.select_action(obs)
            obs, reward, is_terminated, is_truncated, _ = env.step(action)
            episode_return += float(reward)
            is_done = bool(is_terminated or is_truncated)
    finally:
        env.close()

    assert episode_return == 500.0
