"""TODO: see README.md for what belongs in data.py."""

import torch
from torch.utils.data import DataLoader, Dataset

import gymnasium as gym


#-- Episode
from typing import Callable, NamedTuple
import numpy as np

def make_env(name: str, seed: int, render_mode: str | None = None) -> gym.Env:
    """Create an environment whose start states and random actions follow from `seed`."""
   
    env = gym.make(name, render_mode=render_mode)
    env.reset(seed=seed)
    env.action_space.seed(seed=seed)

    return env



def rollout(env: gym.Env, policy):
    """Run one episode and return s (T, 4), a (T,), s_next (T, 4) and the episode return."""
    # 1. reset the env, prepare empty lists
    # 2. until the episode is over: a = policy(s), step, store (s, a, s_next), add the reward
    # 3. move on to the next state
    # 4. convert the lists to arrays: states float32, actions int64
    s, a, s_next = [],[],[]

    # Reset environment to start a new episode
    state, info = env.reset()
    
    
    episode_over = False
    total_reward = 0

    while not episode_over:
        action = policy(state)  # Random action for now - real agents will be smarter!

        next_state, reward, terminated, truncated, info = env.step(action)

        

        total_reward += reward
        episode_over = terminated or truncated

        s.append(state)
        a.append(action)
        s_next.append(next_state)
        state = next_state

    s = np.array(s, dtype=np.float32)
    a = np.array(a, dtype=np.int64)
    s_next = np.array(s_next, dtype=np.float32)

    return s, a, s_next, total_reward
    
    



if __name__ == "__main__":  # temporary check
    env = make_env("CartPole-v1", seed=0)
    s, a, s_next, ret = rollout(env, lambda s: int(env.action_space.sample()))
    print(s.shape, a.shape, s_next.shape, ret)
    print(np.array_equal(s[1:], s_next[:-1]))

