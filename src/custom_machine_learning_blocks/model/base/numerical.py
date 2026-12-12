
import torch
from torch import nn
import torch.nn.functional as F


class PeriodicLinearReLU(nn.Module):
    def __init__(
        self,
        num_features: int,
        embedding_dim: int,
        num_frequencies: int = 16,
        frequency_scale: float = 1.0,
    ):
        super().__init__()

        self.num_features = num_features
        self.num_frequencies = num_frequencies

        # Independent trainable frequencies for each feature.
        self.frequencies = nn.Parameter(
            torch.randn(num_features, num_frequencies) * frequency_scale
        )

        # Independent Linear projection for each feature.
        self.projections = nn.ModuleList([
            nn.Linear(2 * num_frequencies, embedding_dim)
            for _ in range(num_features)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., F)

        Returns:
            (..., F, D)
        """
        if x.shape[-1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} features, got {x.shape[-1]}"
            )

        # (..., F, K)
        angles = 2 * torch.pi * x.unsqueeze(-1) * self.frequencies

        # (..., F, 2K)
        periodic = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=-1,
        )

        # Project each feature independently.
        embeddings = [
            torch.relu(self.projections[i](periodic[..., i, :]))
            for i in range(self.num_features)
        ]

        # (..., F, D)
        return torch.stack(embeddings, dim=-2)


class PiecewiseLinearEncoding(nn.Module):

    def __init__(
        self,
        num_knots=32,
        embedding_dim=16,
        min_value=0.0,
        max_value=1.0,
    ):
        super().__init__()

        self.register_buffer(
            "knots",
            torch.linspace(min_value, max_value, num_knots),
        )

        self.embeddings = nn.Parameter(
            torch.randn(num_knots, embedding_dim) * 0.02
        )

    def forward(self, x):
        # x: (...,)

        # Find interval.
        idx = torch.searchsorted(self.knots, x.contiguous())
        idx = idx.clamp(1, len(self.knots) - 1)

        left = self.knots[idx - 1]
        right = self.knots[idx]

        # Interpolation coefficient.
        alpha = (x - left) / (right - left)

        # Interpolate embeddings.
        e0 = self.embeddings[idx - 1]
        e1 = self.embeddings[idx]

        return (
            (1 - alpha.unsqueeze(-1)) * e0
            + alpha.unsqueeze(-1) * e1
        )
