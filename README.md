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

## Working together

- `main` always runs. Work on a branch (`feature/planner-cem`, `exp/horizon-ablation`, ...) and merge via pull request.
- Every experiment is a config file in `configs/` plus a fixed seed, so every figure in the report can be regenerated.
- Comment the code: the code itself is a graded deliverable.
