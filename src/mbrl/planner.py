"""Model Predictive Control (MPC) planner interfaces, config, and rollout helpers.

The dynamics model and reward interfaces are defined as Protocols below.
TODO: Align DynamicsModel and RewardFn with src/mbrl/model.py and
src/mbrl/reward.py once their function signatures are finalized.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch

VALID_PLANNER_TYPES = ("random_shooting", "cem")


class DynamicsModel(Protocol):
    """Expected interface for a learned state-delta dynamics model.

    TODO: Align this protocol with the final model class or adapter in
    src/mbrl/model.py. The planner expects raw states and discrete actions,
    and expects unnormalised state deltas Δs = s' - s in return.
    """

    def eval(self) -> Any:
        """Switch the model to evaluation mode."""
        ...

    def __call__(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Predict state differences Δs = s' - s for a batch of transitions.

        Args:
            states: current states, (K, state_dim).
            actions: discrete actions in {0, 1}, (K,).

        Returns:
            Predicted state deltas Δs, (K, state_dim).
        """
        ...


class RewardFn(Protocol):
    """Expected interface for CartPole reward and termination evaluation.

    TODO: Align this protocol with the final functions in src/mbrl/reward.py.
    If reward.py exposes separate reward and termination functions, wrap them
    into a single callable matching this protocol.
    """

    def __call__(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute step rewards and termination flags for predicted states.

        Args:
            states: predicted states flattened across rollouts, (N, state_dim).

        Returns:
            Tuple of (rewards, is_terminal), each of shape (N,).
        """
        ...


@dataclass(frozen=True)
class PlannerConfig:
    """MPC planner hyperparameters loaded from an experiment YAML config.

    Args:
        planner_type: optimizer name, either "random_shooting" or "cem".
        horizon: planning horizon H in steps.
        num_sequences: number of sampled action sequences K per iteration.
        cem_iterations: number of CEM sampling and refit iterations.
        cem_elite_fraction: fraction of top sequences kept as CEM elites.
        seed: random seed for the planner's numpy Generator.
    """

    planner_type: str
    horizon: int
    num_sequences: int
    cem_iterations: int
    cem_elite_fraction: float
    seed: int

    def __post_init__(self) -> None:
        """Validate hyperparameter values from the configuration."""
        if self.planner_type not in VALID_PLANNER_TYPES:
            raise ValueError(
                f"Unknown planner type {self.planner_type!r}. "
                f"Expected one of {VALID_PLANNER_TYPES}."
            )
        if self.horizon <= 0:
            raise ValueError(f"horizon must be positive, got {self.horizon}.")
        if self.num_sequences <= 0:
            raise ValueError(
                f"num_sequences must be positive, got {self.num_sequences}."
            )
        if self.cem_iterations <= 0:
            raise ValueError(
                f"cem_iterations must be positive, got {self.cem_iterations}."
            )
        if not 0.0 < self.cem_elite_fraction <= 1.0:
            raise ValueError(
                f"cem_elite_fraction must be in (0, 1], got {self.cem_elite_fraction}."
            )

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> PlannerConfig:
        """Build a PlannerConfig from a parsed experiment YAML dictionary.

        Args:
            config: full experiment config containing "seed" and "planner".

        Returns:
            Validated PlannerConfig instance.
        """
        planner_cfg = config["planner"]
        return cls(
            planner_type=str(planner_cfg["type"]),
            horizon=int(planner_cfg["horizon"]),
            num_sequences=int(planner_cfg["num_sequences"]),
            cem_iterations=int(planner_cfg["cem_iterations"]),
            cem_elite_fraction=float(planner_cfg["cem_elite_fraction"]),
            seed=int(config["seed"]),
        )


def sample_action_sequences(
    num_sequences: int,
    horizon: int,
    probs: np.ndarray,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Sample binary action sequences from per-step Bernoulli probabilities.

    Args:
        num_sequences: number of candidate sequences K.
        horizon: sequence length H.
        probs: probability P(a_h = 1) for each horizon step, (H,).
        rng: seeded numpy Generator used for all sampling.

    Returns:
        Discrete action sequences in {0, 1}, (K, H) with dtype torch.long.
    """
    if probs.shape != (horizon,):
        raise ValueError(f"probs must have shape ({horizon},), got {probs.shape}.")
    draws = rng.random((num_sequences, horizon))
    sequences = (draws < probs).astype(np.int64)
    return torch.from_numpy(sequences)


def rollout_states(
    model: DynamicsModel,
    states: torch.Tensor,
    action_seqs: torch.Tensor,
) -> torch.Tensor:
    """Roll out all candidate action sequences in parallel using delta predictions.

    Args:
        model: learned dynamics model predicting Δs = s' - s.
        states: start state repeated per sequence, (K, state_dim).
        action_seqs: discrete actions in {0, 1}, (K, H).

    Returns:
        Predicted next states for every step, (K, H, state_dim).
    """
    horizon = action_seqs.shape[1]
    current_states = states
    predicted_steps: list[torch.Tensor] = []

    # State-delta rollout as in Nagabandi et al. (2018).
    for step in range(horizon):
        delta = model(current_states, action_seqs[:, step])
        current_states = current_states + delta
        predicted_steps.append(current_states)

    return torch.stack(predicted_steps, dim=1)


def compute_alive_mask(is_terminal: torch.Tensor) -> torch.Tensor:
    """Build a mask that stays False once a rollout reaches a terminal state.

    Args:
        is_terminal: boolean termination flags per predicted state, (K, H).

    Returns:
        Boolean alive mask, (K, H).
    """
    # A cumulative sum stays positive after the first terminal step.
    has_fallen = is_terminal.to(torch.bool).cumsum(dim=1) > 0
    return ~has_fallen


def predicted_returns(
    model: DynamicsModel,
    reward_fn: RewardFn,
    states: torch.Tensor,
    action_seqs: torch.Tensor,
) -> torch.Tensor:
    """Roll out each action sequence in the learned model and sum its reward.

    Args:
        model: learned dynamics model predicting Δs = s' - s.
        reward_fn: callable returning (rewards, is_terminal) for predicted states.
        states: start state repeated per sequence, (K, state_dim).
        action_seqs: discrete actions in {0, 1}, (K, H).

    Returns:
        Predicted return per sequence, (K,).
    """
    num_sequences, horizon = action_seqs.shape
    state_dim = states.shape[1]

    model.eval()
    with torch.no_grad():
        next_states = rollout_states(model, states, action_seqs)
        flat_states = next_states.reshape(num_sequences * horizon, state_dim)
        flat_rewards, flat_terminal = reward_fn(flat_states)
        rewards = flat_rewards.reshape(num_sequences, horizon)
        is_terminal = flat_terminal.reshape(num_sequences, horizon)

        # Rewards after the pole falls do not count, so mask them out.
        alive_mask = compute_alive_mask(is_terminal).to(rewards.dtype)
        return (rewards * alive_mask).sum(dim=1)
