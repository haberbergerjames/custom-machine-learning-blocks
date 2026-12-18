from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from custom_machine_learning_blocks.model.base.numerical import PiecewiseLinearEncoding


class ZeroInflatedGammaPoissonDecoder(nn.Module):
    """Log-space Zero-Inflated Gamma-Poisson (ZINB) count decoder.

    Parameterizes per-gene means via overflow-proof log-proportions scaled analytically
    by library size:
        log_px_scale = log_softmax(mean_head(h), dim=-1)
        log_mu       = log_px_scale + log_total_counts
    so `mu = exp(log_mu)` spans 5+ orders of magnitude cleanly in `(0, total_counts]`
    with O(1) logits and zero `1 / mu` gradient decay on abundant genes.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        size_factor_dim: int = 32,
        *,
        size_factor_min: float = 0.0,
        size_factor_max: float = 1.0,
    ) -> None:
        super().__init__()

        self.size_factor_encoding = PiecewiseLinearEncoding(
            embedding_dim=size_factor_dim,
            min_value=size_factor_min,
            max_value=size_factor_max,
        )

        self.network = nn.Sequential(
            nn.Linear(input_dim + size_factor_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        self.zero_head = nn.Linear(hidden_dim, output_dim)
        self.mean_head = nn.Linear(hidden_dim, output_dim)
        self.variance_head = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        z: torch.Tensor,
        log_total_counts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        z:                [B, K, DIM]
        log_total_counts: [B]

        Returns:
            zero_logits: [B, K, N_GENES]  (smoothly bounded in (-12, 12))
            log_mu:      [B, K, N_GENES]  (log_softmax proportions + log_total_counts)
            log_theta:   [B, K, N_GENES]  (smoothly bounded in (-4, 4) -> theta in [0.018, 54.6])
        """
        B, K, _ = z.shape

        size_factor = self.size_factor_encoding(
            log_total_counts.reshape(B, 1)
        ).expand(-1, K, -1)

        h = torch.cat([z, size_factor], dim=-1)
        h = self.network(h)

        zero_logits = 12.0 * torch.tanh(self.zero_head(h) / 12.0)
        log_px_scale = F.log_softmax(self.mean_head(h), dim=-1)
        log_mu = log_px_scale + log_total_counts.view(B, 1, 1)
        log_theta = 4.0 * torch.tanh(self.variance_head(h) / 4.0)

        return zero_logits, log_mu, log_theta