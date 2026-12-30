# Project 23: Model-Based Control on CartPole

Group project for **192.151 Introduction to Deep Learning (2026W)**.

Model-free RL methods such as policy gradients can learn strong policies, but they usually need many environment
interactions. This project takes a model-based approach instead. We learn a neural network (MLP) model of the
CartPole dynamics from collected transitions and use it for planning with Model Predictive Control (MPC). At each time
step the agent samples action sequences (random shooting / CEM), evaluates them in the learned model, executes only the
first action, and replans from the new state. Because the model can be queried many times without extra real
environment steps, this approach is far more sample-efficient.

On `CartPole-v1` we


1. collect transitions `(s, a, s')` from the real environment,
2. train a neural **dynamics model** `f_θ(s, a) ≈ Δs = s' − s` (MLP, MSE loss, train/val split, early stopping),
3. control the system with **Model Predictive Control (MPC)**: at every step, plan an action sequence of
   horizon `H` with random shooting or CEM on the learned model, execute only the first action, replan,
4. iterate *collect → retrain → control* and report **average episode return vs. environment steps**.

References: Nagabandi et al. 2018 (arXiv:1708.02596), Chua et al. 2018 (PETS, arXiv:1805.12114),
Gymnasium CartPole docs.

## Repository layout

```
configs/        experiment configs (YAML), one file per experiment
src/mbrl/       the library code
  data.py       environment wrapper, rollouts, replay buffer, normalisation
  model.py      dynamics model (MLP predicting Δs) + training loop with early stopping
  planner.py    MPC: random shooting and CEM over discrete action sequences
  reward.py     CartPole reward / termination as a function of predicted states
  loop.py       the model-based RL loop: collect → train → control → evaluate
scripts/        entry points (run an experiment, make plots)
notebooks/      exploration only, nothing the report depends on
results/        run outputs (git-ignored except small summary CSVs / final figures)
report/         report (LaTeX) and presentation
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

CartPole is tiny: everything runs on a laptop CPU, no GPU needed.

## Running the loop

```python
import yaml
from mbrl.loop import run_loop  # with src/ on the Python path

cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
results = run_loop(cfg)  # one dict per round: env_steps, mean_return, returns, val_loss, ...
```

Round 0 is the model trained on random data only. Every later round adds one MPC episode and trains a new model on
all data. Evaluation episodes never become training data and do not count as environment steps.

Run the tests with `pytest`, or `pytest -m "not slow"` for the quick ones.

### Why these defaults

The numbers come from small tests (2 to 5 seeds, shaped reward). They justify the defaults, they are not results for
the report.

| Setting | Before | Now | Why |
|---|---|---|---|
| `loop.start_episodes` | 50 (`data.random_episodes`) | 2 | With 5 or more random episodes the controller already reached 500 before the first round, so the learning curve was flat. With 2 episodes (about 50 steps) it started at 356 on average over 5 seeds. After one MPC episode 4 of 5 seeds reached 500, the fifth (336) needed a second one. 2 is also the minimum: one episode for training, one for validation. |
| `planner.horizon` | 20 | 10 | With 50 sequences, `H = 10` always reached 500 and `H = 30` only about 390. The drop was the same with the exact physics, so it does not come from model errors: a few random sequences cover long horizons badly. |
| `planner.num_sequences` | 500 | 200 | Together with `H = 10`, planning takes about 8 ms instead of 38 ms per step. 50 sequences were already enough at `H = 10`, 200 leaves a margin for a weak early model. |
| `loop.iterations` | 10 | 5 | All 5 seeds reached 500 by round 2. The later rounds check that it stays there: from round 2 on, the mean return of a single seed was between 487 and 500. A run takes about 2 minutes per seed. |
| `planner.reward` | - | `shaped` | With the plain +1 reward (`alive`), about 40 % of the sequences tie for the best return and the planner cannot tell them apart. |

`planner.num_sequences` counts per decision for random shooting but per iteration for CEM. For a fair comparison, divide
it by `cem_iterations` when using CEM (200 sequences are 5 iterations of 40).

`data.random_episodes` stays at 50 because the notebooks use it. `model.ipynb` and `planner.ipynb` now set `H = 20`
(and `K = 500`) themselves, so their saved results stay valid.

## Working together

- `main` always runs. Work on a branch (`feature/planner-cem`, `exp/horizon-ablation`, ...) and merge via pull request.
- Every experiment is a config file in `configs/` plus a fixed seed, so every figure in the report can be regenerated.
- Comment the code: the code itself is a graded deliverable.
