import torch
from torch import nn

from ..blocks.inducing_set import (
    InducingSetTopicSelfAttentionBlock, 
    InducingSetPersistentTopicAttentionBlock
)

class InducingSetTopicSelfAttentionTransformer(nn.Module):
    """Stacks of ISAB-TSA blocks"""

    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        depth=4,
        n_inducing_points=64,
        dropout=0.1,
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            InducingSetTopicSelfAttentionBlock(
                dim=dim,
                hidden_dim=hidden_dim,
                heads=heads,
                n_inducing_points=n_inducing_points,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return self.norm(x)



class PersistISABTransformer(nn.Module):

    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        depth=4,
        n_inducing_points=64,
        dropout=0.1,
    ):
        super().__init__()

        self.dim = dim
        self.n_inducing_points = n_inducing_points

        # Shared initial topic state
        self.initial_topics = nn.Parameter(
            torch.randn(1, n_inducing_points, dim) * 0.02
        )

        self.layers = nn.ModuleList([
            InducingSetPersistentTopicAttentionBlock(
                dim=dim,
                hidden_dim=hidden_dim,
                heads=heads,
                n_inducing_points=n_inducing_points,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, return_topics=False):
        """
        x: (B, N, D)

        Returns:
            x:       (B, N, D)
            topics:  (B, M, D), optionally
        """

        # Initialize persistent topic state once
        topics = self.initial_topics.expand(x.shape[0], -1, -1)

        # Recurrently update tokens and topics
        for layer in self.layers:
            x, topics = layer(x, topics)

        x = self.norm(x)

        if return_topics:
            return x, topics

        return x