import torch
from torch import nn


class InducingSetAttentionBlock(nn.Module):
    """ISAB, design from https://arxiv.org/pdf/1810.00825"""

    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        n_inducing_points=256,
        dropout=0.1,
    ):
        super().__init__()

        assert dim % heads == 0

        self.inducing_topics = nn.Parameter(
            torch.randn(1, n_inducing_points, dim) * 0.02
        )

        self.topic_to_token = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        self.token_to_topic = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        self.ffn_topics = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

        self.ffn_tokens = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, D)

        inducing = self.inducing_topics.expand(x.shape[0], -1, -1)

        # Inducing points aggregate information from tokens
        topics, _ = self.topic_to_token(
            inducing, x, x, need_weights=False
        )

        topics = self.norm1(inducing + self.dropout(topics))
        topics = self.norm2(topics + self.dropout(self.ffn_topics(topics)))

        # Tokens retrieve information from inducing points
        token_updates, _ = self.token_to_topic(
            x, topics, topics, need_weights=False
        )

        x = self.norm3(x + self.dropout(token_updates))
        x = self.norm4(x + self.dropout(self.ffn_tokens(x)))

        return x