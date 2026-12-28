"""TODO: see README.md for what belongs in data.py."""

import torch
from torch.utils.data import DataLoader, Dataset

import gymnasium as gym

def make_env(name: str, seed: int, render_mode: str | None = None) -> gym.Env:
    """Create an environment whose start states and random actions follow from `seed`."""
   
    env = gym.make(name, render_mode=render_mode)
    env.reset(seed=seed)
    env.action_space.seed(seed=seed)

    return env


if __name__ == "__main__":  # temporary check
    for _ in range(2):
        env = make_env("CartPole-v1", seed=0)
        print(env.reset()[0], [int(env.action_space.sample()) for _ in range(8)])


