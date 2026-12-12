from __future__ import annotations

from collections.abc import Iterable, MutableMapping, Sequence
from typing import TypeAlias

import torch
from torch import Tensor, nn


Key: TypeAlias = str


class EmbeddingBagDict(nn.Module, MutableMapping[Key, Tensor]):
    """Trainable string-to-vector dictionary with bag pooling."""

    __hash__ = object.__hash__

    def __init__(
        self,
        embedding_dim: int,
        entries: Iterable[str] | MutableMapping[str, Tensor] = (),
        *,
        default: Tensor | None = None,
        mode: str = "mean",
        device=None,
        dtype=None,
    ):
        super().__init__()

        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")

        if mode not in {"sum", "mean", "max"}:
            raise ValueError("Invalid pooling mode")

        self.embedding_dim = embedding_dim
        self.mode = mode
        self._indices: dict[Key, int] = {}

        # Row zero is reserved for unknown keys.
        weight = torch.zeros(1, embedding_dim, device=device, dtype=dtype)

        if default is not None:
            weight[0] = torch.as_tensor(
                default, device=device, dtype=dtype
            )

        self.embedding_bag = nn.EmbeddingBag(
            1,
            embedding_dim,
            mode=mode,
            _weight=weight,
        )

        if isinstance(entries, MutableMapping):
            for key, value in entries.items():
                self.add(key, value)
        else:
            for key in entries:
                self.add(key)

    @property
    def weight(self) -> nn.Parameter:
        return self.embedding_bag.weight

    @property
    def default(self) -> Tensor:
        return self.weight[0]

    def _validate_key(self, key: str) -> str:
        if not isinstance(key, str):
            raise TypeError("Keys must be strings")
        if not key:
            raise ValueError("Keys must not be empty")
        return key

    def _validate_vector(self, value: Tensor) -> Tensor:
        value = torch.as_tensor(
            value,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )

        if value.shape != (self.embedding_dim,):
            raise ValueError(
                f"Expected ({self.embedding_dim},), got {tuple(value.shape)}"
            )

        return value

    def add(self, key: str, value: Tensor | None = None) -> Tensor:
        key = self._validate_key(key)

        if key in self._indices:
            if value is not None:
                self[key] = value
            return self[key]

        # Append a new row.
        old_weight = self.weight.detach()
        new_weight = torch.empty(
            old_weight.shape[0] + 1,
            self.embedding_dim,
            device=old_weight.device,
            dtype=old_weight.dtype,
        )

        with torch.no_grad():
            new_weight[:-1].copy_(old_weight)
            new_weight[-1].normal_(std=0.02)

            if value is not None:
                new_weight[-1].copy_(self._validate_vector(value))

        self.embedding_bag = nn.EmbeddingBag(
            new_weight.shape[0],
            self.embedding_dim,
            mode=self.mode,
            _weight=new_weight,
        )

        self._indices[key] = new_weight.shape[0] - 1

        return self[key]

    def __getitem__(self, key: str) -> Tensor:
        key = self._validate_key(key)
        return self.weight[self._indices.get(key, 0)]

    def __setitem__(self, key: str, value: Tensor) -> None:
        key = self._validate_key(key)

        if key not in self._indices:
            self.add(key, value)
            return

        with torch.no_grad():
            self.weight[self._indices[key]].copy_(
                self._validate_vector(value)
            )

    def __delitem__(self, key: str) -> None:
        key = self._validate_key(key)

        if key not in self._indices:
            raise KeyError(key)

        del self._indices[key]

    def __iter__(self):
        return iter(self._indices)

    def __len__(self):
        return len(self._indices)

    def indices(self, keys: Sequence[str]) -> Tensor:
        return torch.tensor(
            [self._indices.get(self._validate_key(k), 0) for k in keys],
            dtype=torch.long,
            device=self.weight.device,
        )

    def forward(
        self,
        bags: Sequence[str] | Sequence[Sequence[str]],
    ) -> Tensor:

        if not bags:
            raise ValueError("bags must not be empty")

        # A single bag.
        if isinstance(bags[0], str):
            indices = self.indices(bags)
            return self.embedding_bag(
                indices,
                torch.tensor([0], device=indices.device),
            ).squeeze(0)

        # A batch of bags.
        lengths = torch.tensor(
            [len(bag) for bag in bags],
            device=self.weight.device,
        )

        if (lengths == 0).any():
            raise ValueError("Bags must not be empty")

        flat = [key for bag in bags for key in bag]
        offsets = torch.cat([
            lengths.new_zeros(1),
            lengths.cumsum(0)[:-1],
        ])

        return self.embedding_bag(
            self.indices(flat),
            offsets,
        )
