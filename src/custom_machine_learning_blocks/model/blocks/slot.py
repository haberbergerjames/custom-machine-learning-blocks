from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base.numerical import LearnableRoPE


@dataclass
class SlotAttentionConfig:
    n_topics: int = 128
    topic_dim: int = 128
    input_dim: int = 64
    hidden_dim: int = 128
    output_dim: int = 64
    n_iterations: int = 3


def make_projection(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, output_dim),
    )



class SlotAttention(nn.Module):

    def __init__(self, config: SlotAttentionConfig):
        super().__init__()

        self.config = config

        self.k_embed = make_projection(
            config.input_dim,
            config.hidden_dim,
            config.topic_dim,
        )

        self.q_embed = make_projection(
            config.topic_dim,
            config.hidden_dim,
            config.topic_dim,
        )

        self.v_embed = make_projection(
            config.input_dim,
            config.hidden_dim,
            config.topic_dim,
        )

        self.gru = nn.GRUCell(
            config.topic_dim,
            config.topic_dim,
        )

        self.norm_input = nn.LayerNorm(config.input_dim)
        self.norm_slots = nn.LayerNorm(config.topic_dim)
        self.norm_mlp = nn.LayerNorm(config.topic_dim)

        self.mlp = nn.Sequential(
            nn.Linear(config.topic_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.topic_dim),
        )

        self.scale = config.topic_dim ** -0.5

        self.output_projection = nn.Linear(
            config.topic_dim,
            config.output_dim,
        )

    def forward(self, x, slots=None):

        batch_size = x.shape[0]
        config = self.config

        x = self.norm_input(x)

        k = self.k_embed(x)
        v = self.v_embed(x)

        if slots is None:
            slots = torch.randn(
                batch_size,
                config.n_topics,
                config.topic_dim,
                device=x.device,
                dtype=x.dtype,
            )

        # Preserve initial topic representations
        initial_slots = slots

        for _ in range(config.n_iterations):

            q = self.q_embed(self.norm_slots(slots))

            attention = torch.softmax(
                torch.bmm(k, q.transpose(1, 2)) * self.scale,
                dim=-1,
            )

            attention = attention / (
                attention.sum(dim=1, keepdim=True) + 1e-8
            )

            updates = torch.bmm(
                attention.transpose(1, 2),
                v,
            )

            slots = self.gru(
                updates.reshape(-1, config.topic_dim),
                slots.reshape(-1, config.topic_dim),
            ).reshape(
                batch_size,
                config.n_topics,
                config.topic_dim,
            )

            slots = slots + self.mlp(self.norm_mlp(slots))

            # Retain initial topic representations
            slots = slots + initial_slots

        return self.output_projection(slots)


class RoPESlotAttention(nn.Module):

    def __init__(self, config: SlotAttentionConfig):
        super().__init__()

        self.config = config

        self.rope = LearnableRoPE(config.topic_dim, base=20)

        self.k_embed = make_projection(
            config.input_dim,
            config.hidden_dim,
            config.topic_dim,
        )

        self.q_embed = make_projection(
            config.topic_dim,
            config.hidden_dim,
            config.topic_dim,
        )

        self.v_embed = make_projection(
            config.input_dim,
            config.hidden_dim,
            config.topic_dim,
        )

        self.slot_magnitude = nn.Linear(
            config.topic_dim,
            1,
        )

        self.gru = nn.GRUCell(
            config.topic_dim,
            config.topic_dim,
        )

        self.norm_input = nn.LayerNorm(config.input_dim)
        self.norm_slots = nn.LayerNorm(config.topic_dim)
        self.norm_mlp = nn.LayerNorm(config.topic_dim)

        self.mlp = nn.Sequential(
            nn.Linear(config.topic_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.topic_dim),
        )

        self.scale = config.topic_dim ** -0.5

        self.output_projection = nn.Linear(
            config.topic_dim,
            config.output_dim,
        )

    def forward(self, x, magnitude, slots=None):

        batch_size = x.shape[0]
        config = self.config

        x = self.norm_input(x)

        k = self.k_embed(x)
        v = self.v_embed(x)

        if slots is None:
            slots = torch.randn(
                batch_size,
                config.n_topics,
                config.topic_dim,
                device=x.device,
                dtype=x.dtype,
            )

        # Preserve initial topic representations
        initial_slots = slots

        for _ in range(config.n_iterations):

            q = self.q_embed(self.norm_slots(slots))

            q_magnitude = self.slot_magnitude(slots).squeeze(-1)

            q = self.rope(q, q_magnitude)
            k_rope = self.rope(k, magnitude)

            attention = torch.softmax(
                torch.bmm(k_rope, q.transpose(1, 2)) * self.scale,
                dim=-1,
            )

            attention = attention / (
                attention.sum(dim=1, keepdim=True) + 1e-8
            )

            updates = torch.bmm(
                attention.transpose(1, 2),
                v,
            )

            slots = self.gru(
                updates.reshape(-1, config.topic_dim),
                slots.reshape(-1, config.topic_dim),
            ).reshape(
                batch_size,
                config.n_topics,
                config.topic_dim,
            )

            slots = slots + self.mlp(
                self.norm_mlp(slots)
            )

            # Retain initial topic representations
            slots = slots + initial_slots

        return self.output_projection(slots)
