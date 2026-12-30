"""Dynamics model: an MLP that predicts the state change, and its training loop."""

import copy

import torch
from torch import nn

class DynamicsModel(nn.Module):
    """MLP that predicts the state change ds = s_next - s from state and action."""

    def __init__(self, hidden_sizes):
        super().__init__()
        h1, h2 = hidden_sizes
        # SiLU is smooth like the real dynamics. ReLU is piecewise linear and was clearly worse
        # in states with little training data.
        self.net = nn.Sequential(
            nn.Linear(5,h1),
            nn.SiLU(),
            nn.Linear(h1,h2),
            nn.SiLU(),
            nn.Linear(h2, 4)
        )

        self.register_buffer("s_mean", torch.zeros(4))
        self.register_buffer("s_std", torch.ones(4))
        self.register_buffer("ds_mean", torch.zeros(4))
        self.register_buffer("ds_std", torch.ones(4))

    def predict_normalised(self, s, a):
        """Predict the normalised change. Only the training loss needs this."""
        # s: (N, 4) float, a: (N,) int  ->  ds_norm: (N, 4)
        # 1. turn a into a float column of shape (N, 1)   (hint: unsqueeze)
        # 2. join s and a into one input                  (hint: torch.cat, dim=1)
        # 3. send it through the network
        a= a.unsqueeze(1)
    
        s = (s - self.s_mean) / self.s_std.clamp_min(1e-6)
        x = torch.cat([s, a], dim=1)               # (batch, 5)
        return self.net(x)                                # (batch, 4)

    def forward(self, s, a):
        """Predict the real change ds = s_next - s in real units. The planner calls this."""
        return self.predict_normalised(s, a) * self.ds_std + self.ds_mean

    def set_normalisation(self, s, s_next):
        """Compute mean and std of s and ds. Call with training data only."""
        ds = s_next - s

        self.s_mean = s.mean(0)
        self.ds_mean = ds.mean(0)

        self.s_std = s.std(0)
        self.ds_std = ds.std(0)

    @torch.no_grad()
    def predict(self, s, a):
        """Predict the real next state."""
        return s + self(s, a)


def loss_fn(model, s, a, s_next):
    """MSE between the predicted and the true normalised change."""
    ds = s_next - s
    ds_norm = (ds - model.ds_mean) / model.ds_std
    return nn.functional.mse_loss(model.predict_normalised(s, a), ds_norm)


def train_model(model, train_loader, val_loader, lr, max_epochs, patience):
    """Train with Adam and early stopping, return the train and validation loss of every epoch.

    Stops when the validation loss has not improved for `patience` epochs. The model ends up
    with the weights of its best epoch, not of its last one.
    """
    # mean and std come from the training data only, the validation data must stay unseen
    model.set_normalisation(train_loader.dataset.s, train_loader.dataset.s_next)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train": [], "val": []}

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())  # a real copy, training changes the originals
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        # Training: one weight update per batch
        train_loss = 0.0
        for s, a, s_next in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model, s, a, s_next)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(s)  # the last batch is smaller, so weight by its size

        # Validation: only measure, no weight updates
        val_loss = 0.0
        with torch.no_grad():
            for s, a, s_next in val_loader:
                val_loss += loss_fn(model, s, a, s_next).item() * len(s)

        history["train"].append(train_loss / len(train_loader.dataset))
        history["val"].append(val_loss / len(val_loader.dataset))

        # Early stopping: remember the best weights, stop after `patience` epochs without a new best
        if history["val"][-1] < best_val_loss:
            best_val_loss = history["val"][-1]
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_weights)
    return history
