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
        

    def forward(self, s, a):
        # s: (N, 4) float, a: (N,) int  ->  ds: (N, 4)
        # 1. turn a into a float column of shape (N, 1)   (hint: unsqueeze)
        # 2. join s and a into one input                  (hint: torch.cat, dim=1)
        # 3. send it through the network
        a= a.unsqueeze(1)
        
        x = torch.cat([s, a], dim=1)               # (batch, 6)
        return self.net(x)                                # (batch, 4)


if __name__ == "__main__":  # temporary check
    model = DynamicsModel([128, 128])
    print(model(torch.randn(32, 4), torch.randint(0, 2, (32,))).shape)   # (32, 4)
    print(sum(p.numel() for p in model.parameters()))