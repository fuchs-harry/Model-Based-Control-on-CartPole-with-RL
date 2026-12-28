"""TODO: see README.md for what belongs in model.py."""
import torch
from torch import nn

class DynamicsModel(nn.Module):
    """MLP that predicts the state change ds = s_next - s from state and action."""

    def __init__(self, hidden_sizes):
        super().__init__()
        h1, h2 = hidden_sizes
        self.net = nn.Sequential(
            nn.Linear(5,h1),
            nn.ReLU(),
            nn.Linear(h1,h2),
            nn.ReLU(),
            nn.Linear(h2, 4)
        )

        self.register_buffer("s_mean", torch.zeros(4))
        self.register_buffer("s_std", torch.ones(4))
        self.register_buffer("ds_mean", torch.zeros(4))
        self.register_buffer("ds_std", torch.ones(4))

    def forward(self, s, a):
        # s: (N, 4) float, a: (N,) int  ->  ds: (N, 4)
        # 1. turn a into a float column of shape (N, 1)   (hint: unsqueeze)
        # 2. join s and a into one input                  (hint: torch.cat, dim=1)
        # 3. send it through the network
        a= a.unsqueeze(1)
    
        s = (s - self.s_mean) / self.s_std.clamp_min(1e-6)
        x = torch.cat([s, a], dim=1)               # (batch, 6)
        return self.net(x)                                # (batch, 4)

    def set_normalisation(self, s, s_next):
        """Compute mean and std of s and ds. Call with training data only."""
        ds = s_next - s

        self.s_mean = s.mean(0)
        self.ds_mean = ds.mean(0)

        self.s_std = s.std(0)
        self.ds_std = ds.std(0)

    @torch.no_grad()
    def predict(self, s, a):
        """Predict the real next state (for the planner)."""
        ds_norm = self(s, a)                      # 1. normalised change
        ds = ds_norm * self.ds_std + self.ds_mean # 2. real change
        return s + ds                             # 3. next state
        

if __name__ == "__main__":  # temporary check
    model = DynamicsModel([128, 128])
    print(model(torch.randn(32, 4), torch.randint(0, 2, (32,))).shape)   # (32, 4)
    print(sum(p.numel() for p in model.parameters()))