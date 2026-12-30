"""The model-based RL loop: collect -> train -> control, repeated.

A good model needs data from the states a good controller visits, but a good controller needs a good
model. The loop improves both in turn: the current model controls the real environment, the new
transitions are added to the data, and the model is trained again on everything (data aggregation as
in Nagabandi et al., 2018).
"""

import torch

from mbrl.data import collect, make_env, make_loaders
from mbrl.model import DynamicsModel, train_model
from mbrl.planner import MPCPlanner
from mbrl.reward import AliveReward, ShapedReward

REWARDS = {"alive": AliveReward(), "shaped": ShapedReward()}

# Test episodes start from other states than the training episodes
EVAL_SEED_OFFSET = 10_000


def fit_model(episodes, cfg):
    """Train a new model on all episodes and return it with its best validation loss.

    Every round starts from new weights. The train/validation split changes when episodes are added,
    so a model from the previous round may already have seen the new validation episodes.
    """
    model_cfg = cfg["model"]
    train_loader, val_loader = make_loaders(
        episodes, cfg["data"]["val_fraction"], model_cfg["batch_size"], cfg["seed"],
        mirror=cfg["data"]["mirror"],
    )

    torch.manual_seed(cfg["seed"])  # initial weights and batch order
    model = DynamicsModel(model_cfg["hidden_sizes"])
    history = train_model(
        model, train_loader, val_loader,
        lr=model_cfg["lr"],
        max_epochs=model_cfg["max_epochs"],
        patience=model_cfg["early_stopping_patience"],
    )
    return model, min(history["val"])


def evaluate(model, cfg):
    """Control the real environment with MPC and return the episode returns.

    These episodes only measure the controller. They are never used as training data and do not
    count as environment steps. Every call uses the same start states, so rounds are comparable.
    """
    env = make_env(cfg["env"], cfg["seed"] + EVAL_SEED_OFFSET)
    planner = MPCPlanner.from_config(cfg, model, REWARDS[cfg["planner"]["reward"]])
    episodes = collect(env, planner.select_action, cfg["loop"]["eval_episodes"])
    env.close()
    return [float(ret) for s, a, s_next, ret in episodes]


def run_loop(cfg, verbose=True):
    """Run the whole loop and return one dict per round: the points of the learning curve.

    Round 0 is the model trained on random data only. Every later round first adds
    `episodes_per_iteration` MPC episodes, so there are `iterations + 1` rounds.
    """
    loop_cfg = cfg["loop"]
    env = make_env(cfg["env"], cfg["seed"])
    episodes = collect(env, lambda s: env.action_space.sample(), loop_cfg["start_episodes"])

    results = []
    for iteration in range(loop_cfg["iterations"] + 1):
        # Collect: from round 1 on, the model of the previous round controls the environment
        if iteration > 0:
            planner = MPCPlanner.from_config(cfg, model, REWARDS[cfg["planner"]["reward"]])
            episodes += collect(env, planner.select_action, loop_cfg["episodes_per_iteration"])

        # Train on all data so far, then measure how well the new model controls
        model, val_loss = fit_model(episodes, cfg)
        returns = evaluate(model, cfg)

        results.append({
            "seed": cfg["seed"],
            "iteration": iteration,
            "env_steps": sum(len(a) for s, a, s_next, ret in episodes),
            "mean_return": sum(returns) / len(returns),
            "returns": returns,
            "val_loss": val_loss,
        })
        if verbose:
            r = results[-1]
            print(f"round {iteration}: {r['env_steps']:5d} steps, "
                  f"mean return {r['mean_return']:5.1f}, val loss {val_loss:.5f}", flush=True)

    env.close()
    return results
