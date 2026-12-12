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



class InducingSetTopicSelfAttentionBlock(nn.Module):
    """ISAB, but topics communicate with one another."""

    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        n_inducing_points=64,
        dropout=0.1,
    ):
        super().__init__()

        assert dim % heads == 0

        # Learned inducing queries
        self.inducing_topics = nn.Parameter(
            torch.randn(1, n_inducing_points, dim) * 0.02
        )

        # Extract topics from tokens
        self.token_to_topics = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        # Topic-to-topic communication
        self.topic_self_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        # Broadcast topics back to tokens
        self.topics_to_token = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        # Feed-forward networks
        self.ffn_topics = self._make_ffn(dim, hidden_dim, dropout)
        self.ffn_topic_self = self._make_ffn(dim, hidden_dim, dropout)
        self.ffn_tokens = self._make_ffn(dim, hidden_dim, dropout)

        # Layer norms
        self.norm_topics1 = nn.LayerNorm(dim)
        self.norm_topics2 = nn.LayerNorm(dim)

        self.norm_self1 = nn.LayerNorm(dim)
        self.norm_self2 = nn.LayerNorm(dim)

        self.norm_tokens1 = nn.LayerNorm(dim)
        self.norm_tokens2 = nn.LayerNorm(dim)

        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _make_ffn(dim, hidden_dim, dropout):
        return nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        """
        x: (B, N, D)

        Returns:
            x: (B, N, D)
        """

        # 1. Generate topics from current tokens
        inducing = self.inducing_topics.expand(
            x.shape[0], -1, -1
        )

        topics, _ = self.token_to_topics(
            inducing, x, x, need_weights=False
        )

        topics = self.norm_topics1(
            inducing + self.dropout(topics)
        )

        topics = self.norm_topics2(
            topics + self.dropout(self.ffn_topics(topics))
        )

        # 2. Allow topics to communicate
        topic_updates, _ = self.topic_self_attention(
            topics, topics, topics, need_weights=False
        )

        topics = self.norm_self1(
            topics + self.dropout(topic_updates)
        )

        topics = self.norm_self2(
            topics + self.dropout(self.ffn_topic_self(topics))
        )

        # 3. Broadcast updated topics to tokens
        token_updates, _ = self.topics_to_token(
            x, topics, topics, need_weights=False
        )

        x = self.norm_tokens1(
            x + self.dropout(token_updates)
        )

        x = self.norm_tokens2(
            x + self.dropout(self.ffn_tokens(x))
        )

        return x



class InducingSetPersistentTopicAttentionBlock(nn.Module):
    """ISAB, but topics communicate with one another, 
    and topic representations are passed as an output"""

    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        n_inducing_points=64,
        dropout=0.1,
    ):
        super().__init__()

        assert dim % heads == 0

        # Learned queries used to extract new topic information
        self.inducing_topics = nn.Parameter(
            torch.randn(1, n_inducing_points, dim) * 0.02
        )

        # Extract information from tokens
        self.token_to_topics = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        # Update persistent topics using newly extracted information
        self.update_topics = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        # Allow topics to communicate with one another
        self.topic_self_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        # Broadcast updated topics back to tokens
        self.topics_to_token = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        # Separate FFNs for each representation
        self.ffn_new_topics = self._make_ffn(dim, hidden_dim, dropout)
        self.ffn_update = self._make_ffn(dim, hidden_dim, dropout)
        self.ffn_topic_self = self._make_ffn(dim, hidden_dim, dropout)
        self.ffn_tokens = self._make_ffn(dim, hidden_dim, dropout)

        # Normalization
        self.norm_new = nn.LayerNorm(dim)

        self.norm_update1 = nn.LayerNorm(dim)
        self.norm_update2 = nn.LayerNorm(dim)

        self.norm_self1 = nn.LayerNorm(dim)
        self.norm_self2 = nn.LayerNorm(dim)

        self.norm_tokens = nn.LayerNorm(dim)
        self.norm_tokens_ffn = nn.LayerNorm(dim)

        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _make_ffn(dim, hidden_dim, dropout):
        return nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x, topics):
        """
        x:      (B, N, D) token representations
        topics: (B, M, D) persistent topic state

        Returns:
            x:      updated token representations
            topics: updated persistent topic state
        """

        # 1. Extract new information from tokens
        inducing = self.inducing_topics.expand(x.shape[0], -1, -1)

        new_topics, _ = self.token_to_topics(
            inducing, x, x, need_weights=False
        )

        new_topics = self.norm_new(inducing + self.dropout(new_topics))
        new_topics = new_topics + self.dropout(
            self.ffn_new_topics(new_topics)
        )

        # 2. Update persistent topics with new information
        topic_updates, _ = self.update_topics(
            topics,
            new_topics,
            new_topics,
            need_weights=False,
        )

        topics = self.norm_update1(
            topics + self.dropout(topic_updates)
        )

        topics = self.norm_update2(
            topics + self.dropout(self.ffn_update(topics))
        )

        # 3. Allow persistent topics to communicate
        topic_updates, _ = self.topic_self_attention(
            topics, topics, topics, need_weights=False
        )

        topics = self.norm_self1(
            topics + self.dropout(topic_updates)
        )

        topics = self.norm_self2(
            topics + self.dropout(self.ffn_topic_self(topics))
        )

        # 4. Broadcast updated topic information to tokens
        token_updates, _ = self.topics_to_token(
            x, topics, topics, need_weights=False
        )

        x = self.norm_tokens(
            x + self.dropout(token_updates)
        )

        x = self.norm_tokens_ffn(
            x + self.dropout(self.ffn_tokens(x))
        )

        return x, topic