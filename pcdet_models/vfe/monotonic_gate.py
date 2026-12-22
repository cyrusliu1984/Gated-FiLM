import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MonotonicDistanceGate(nn.Module):
    """
    Monotonically decaying neural distance confidence gate g(R) in (0, 1)^C.

    Parameterization:
        x = R / R_ref
        W1 = softplus(raw_w1) > 0      (shape: [H, 1])
        W2 = -softplus(raw_w2) < 0     (shape: [C, H])
        h  = ReLU(W1 * x + b1)         (monotonically non-decreasing in R)
        g  = sigmoid(W2 * h + b2)      (monotonically non-increasing in R)

    Mathematical properties guaranteed throughout training:
        1. dg_c / dR <= 0 for all R >= 0 (never inverts into far-ON / near-OFF).
        2. lim_{R -> inf} g_c(R) = 0 for all finite parameters (noise immunity at far range).
        3. Distinct initial ReLU knots break hidden-neuron symmetry cleanly.
    """

    def __init__(self, hidden_dim: int = 16, out_dim: int = 2, r_ref: float = 30.0, activation: str = 'relu'):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.r_ref = float(r_ref)
        self.activation = str(activation).lower()
        assert self.activation in ('relu', 'softplus'), f"Unsupported activation: {activation}"

        self.raw_w1 = nn.Parameter(torch.empty(self.hidden_dim, 1))
        self.b1 = nn.Parameter(torch.empty(self.hidden_dim))
        self.raw_w2 = nn.Parameter(torch.empty(self.out_dim, self.hidden_dim))
        self.b2 = nn.Parameter(torch.empty(self.out_dim))
        self.reset_parameters()

    def _act(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == 'softplus':
            return F.softplus(z, beta=2.0)
        return F.relu(z)

    def reset_parameters(self):
        with torch.no_grad():
            # Spread activation knots across x = R / R_ref in [0.45, 1.35]
            # (e.g. 13.5m to 40.5m when R_ref = 30m) so near-field stays ~0.95+
            # and transition midpoint sits smoothly around R = R_ref.
            w1_init = torch.linspace(1.8, 2.2, self.hidden_dim).unsqueeze(1)
            knots = torch.linspace(0.45, 1.35, self.hidden_dim)
            self.raw_w1.copy_(torch.log(torch.expm1(w1_init)))
            self.b1.copy_(-w1_init.squeeze(1) * knots)

            h_at_ref = self._act(w1_init.squeeze(1) * (1.0 - knots))
            h_sum = float(h_at_ref.sum().item())
            b2_val = 3.2
            w2_mag = b2_val / max(h_sum, 1e-4)

            w2_init = torch.full((self.out_dim, self.hidden_dim), w2_mag)
            if self.out_dim >= 2:
                # Mild channel asymmetry so rho_hat and delta_rho can specialize cleanly
                w2_init[0] *= torch.linspace(0.95, 1.05, self.hidden_dim)
                w2_init[1] *= torch.linspace(1.05, 0.95, self.hidden_dim)
            self.raw_w2.copy_(torch.log(torch.expm1(w2_init)))
            self.b2.fill_(b2_val)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """
        Args:
            depth: Tensor of shape (..., 1) containing Euclidean point distances R (meters).
        Returns:
            gate: Tensor of shape (..., out_dim) in (0, 1).
        """
        x = torch.clamp(depth, min=0.0) / self.r_ref
        w1 = F.softplus(self.raw_w1)
        w2 = -F.softplus(self.raw_w2)
        h = self._act(F.linear(x, w1, self.b1))
        logits = F.linear(h, w2, self.b2)
        return torch.sigmoid(logits)

    @torch.no_grad()
    def inspect_gate_curve(self, distances=None):
        """Return distance array and corresponding gate values for logging/plotting."""
        device = self.raw_w1.device
        if distances is None:
            distances = torch.linspace(0.0, 70.0, 71, device=device)
        else:
            distances = torch.as_tensor(distances, dtype=torch.float32, device=device)
        gates = self.forward(distances.unsqueeze(-1))
        return distances.cpu().numpy(), gates.cpu().numpy()
