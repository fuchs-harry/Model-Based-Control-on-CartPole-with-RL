"""TODO: see README.md for what belongs in data.py."""

import torch
from torch.utils.data import DataLoader, Dataset, random_split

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
    
    
def collect(env, policy, num_episodes):
    """Run several episodes and return them as a list."""
    episodes = []
    for i_episode in range(num_episodes):
        episodes.append(rollout(env,policy=policy))
    return episodes

class TransitionDataset(Dataset):
    """All transitions (s, a, s_next) of the given episodes."""

    def __init__(self, episodes):
        # join the arrays of all episodes (np.concatenate) and convert them
        # with torch.from_numpy:  self.s (N, 4), self.a (N,), self.s_next (N, 4)
        s, a, s_next, ret = zip(*episodes)

        s      = np.concatenate(s)
        a      = np.concatenate(a)
        s_next = np.concatenate(s_next)
        ret    = np.array(ret, dtype=np.float32)   # shape (n_episodes,)


        self.s      = torch.from_numpy(s).float()
        self.a      = torch.from_numpy(a).long()        # diskrete Actions
        self.s_next = torch.from_numpy(s_next).float()
        self.ret    = torch.from_numpy(ret).float()

    def add_mirrored(self):
        """Add the mirror image of every transition, which doubles the data.

        CartPole is symmetric: with left and right swapped, all four state values change their
        sign and action 0 (push left) becomes action 1 (push right).
        """
        self.s      = torch.cat([self.s, -self.s])
        self.a      = torch.cat([self.a, 1 - self.a])
        self.s_next = torch.cat([self.s_next, -self.s_next])

    def __len__(self):
        # number of transitions N
        return len(self.s)

    def __getitem__(self, i):
        # transition number i as a tuple (s, a, s_next)
        return self.s[i], self.a[i], self.s_next[i]


def make_loaders(episodes, val_fraction, batch_size, seed, mirror=False):
    """Split the episodes and return a train and a validation DataLoader.

    With `mirror`, the training data also contains the mirror image of every transition. The
    validation data always stays as it was recorded.
    """
    # 1. random_split(episodes, [train number, val number], generator=...)
    #    for a fixed split: torch.Generator().manual_seed(seed)
    # 2. one TransitionDataset for each part
    # 3. one DataLoader for each part

    if len(episodes) < 2:
        raise ValueError("Need at least 2 episodes, one for training and one for validation.")

    # The RL loop starts with very few episodes, so always keep at least one for validation
    num_val = max(1, int(len(episodes) * val_fraction))

    train_ds, val_ds = random_split(
    episodes, [len(episodes) - num_val, num_val],
    generator=torch.Generator().manual_seed(seed)   # reproducible
    )

    train_ds = TransitionDataset(train_ds)
    val_ds = TransitionDataset(val_ds)
    if mirror:
        train_ds.add_mirrored()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader
