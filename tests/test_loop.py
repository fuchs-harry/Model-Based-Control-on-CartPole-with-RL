"""Tests for src/mbrl/loop.py and the train/validation split it depends on."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import random_split

from mbrl.data import collect, make_env, make_loaders
from mbrl.loop import run_loop

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def fake_episodes(num_episodes, length=3):
    """Episodes whose states all contain the episode number, so they can be told apart."""
    return [
        (np.full((length, 4), i, dtype=np.float32), np.zeros(length, dtype=np.int64),
         np.full((length, 4), i, dtype=np.float32), float(length))
        for i in range(num_episodes)
    ]


def episode_numbers(loader):
    return set(loader.dataset.s[:, 0].int().tolist())


@pytest.fixture
def small_cfg():
    """The default config, reduced so that the loop runs in seconds."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["model"].update(hidden_sizes=[16, 16], max_epochs=2)
    cfg["planner"].update(horizon=3, num_sequences=8)
    cfg["loop"].update(iterations=2, eval_episodes=2)
    return cfg


@pytest.mark.parametrize("num_episodes", [2, 3, 4, 5, 10])
def test_split_keeps_whole_episodes_in_both_parts(num_episodes):
    train, val = make_loaders(fake_episodes(num_episodes), 0.2, 64, seed=0)

    assert episode_numbers(train) and episode_numbers(val)
    assert not episode_numbers(train) & episode_numbers(val)
    assert episode_numbers(train) | episode_numbers(val) == set(range(num_episodes))


def test_split_of_50_episodes_is_unchanged():
    """The notebooks use 50 episodes, their results must stay valid."""
    _, val = make_loaders(fake_episodes(50), 0.2, 64, seed=0)
    _, expected = random_split(range(50), [0.8, 0.2], torch.Generator().manual_seed(0))

    assert episode_numbers(val) == set(expected)


def test_split_needs_two_episodes():
    with pytest.raises(ValueError):
        make_loaders(fake_episodes(1), 0.2, 64, seed=0)


def test_loop_counts_only_training_steps(small_cfg):
    results = run_loop(small_cfg, verbose=False)

    env = make_env(small_cfg["env"], small_cfg["seed"])
    start = collect(env, lambda s: env.action_space.sample(), small_cfg["loop"]["start_episodes"])
    steps = [r["env_steps"] for r in results]

    assert [r["iteration"] for r in results] == [0, 1, 2]
    assert steps[0] == sum(len(a) for s, a, s_next, ret in start)  # no evaluation steps
    assert steps[0] < steps[1] < steps[2]
    assert all(len(r["returns"]) == 2 for r in results)


def test_loop_is_reproducible_and_keeps_the_config(small_cfg):
    before = copy.deepcopy(small_cfg)

    assert run_loop(small_cfg, verbose=False) == run_loop(small_cfg, verbose=False)
    assert small_cfg == before
