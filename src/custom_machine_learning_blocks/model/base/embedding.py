from __future__ import annotations

from collections.abc import Iterable, Iterator, MutableMapping, Sequence
from typing import overload
from typing import TypeAlias

import torch
from torch import Tensor, nn


Key: TypeAlias = str


class EmbeddingBagDict(nn.Module, MutableMapping[Key, Tensor]):
    """A trainable string-to-vector dictionary with embedding-bag lookup.

    ``table[key]`` returns one embedding vector. Missing keys return the
    trainable default vector. Calling the object pools one or more bags:

    >>> table = EmbeddingBagDict(8, {"TP53": 0.1})
    >>> table["TP53"].shape
    torch.Size([8])
    >>> table(["TP53", "BRCA1"]).shape  # one mean-pooled bag
    torch.Size([8])
    >>> table([["TP53"], ["BRCA1", "MYC"]]).shape  # a batch of bags
    torch.Size([2, 8])

    Rows are appended when keys are added. Deleting a key removes it from the
    mapping but leaves its old row allocated, which keeps all existing row
    indices stable. Add keys before constructing an optimizer when possible;
    resizing replaces the underlying ``EmbeddingBag`` parameter.
    """

    # MutableMapping supplies value-based equality and consequently disables
    # hashing. nn.Module uses module identity in parameter traversal, so retain
    # identity hashing here.
    __hash__ = object.__hash__

    def __init__(
        self,
        embedding_dim: int,
        entries: Iterable[str] | MutableMapping[str, Tensor] = (),
        *,
        default: Tensor | None = None,
        mode: str = "mean",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        if mode not in {"sum", "mean", "max"}:
            raise ValueError("mode must be 'sum', 'mean', or 'max'")
        self.embedding_dim = embedding_dim
        self.mode = mode
        self._indices: dict[str, int] = {}

        initial = torch.zeros(1, embedding_dim, device=device, dtype=dtype)
        if default is not None:
            default = torch.as_tensor(default, device=device, dtype=dtype)
            if default.shape != (embedding_dim,):
                raise ValueError(f"embedding must have shape ({embedding_dim},)")
            initial[0].copy_(default)
        self.embedding_bag = nn.EmbeddingBag(
            1,
            embedding_dim,
            mode=mode,
            _weight=initial,
            device=device,
            dtype=dtype,
        )

        if isinstance(entries, MutableMapping):
            for key, value in entries.items():
                self.add(key, value)
        else:
            for key in entries:
                self.add(key)

    @property
    def default(self) -> Tensor:
        """The trainable vector used for missing keys."""
        return self.embedding_bag.weight[0]

    @default.setter
    def default(self, value: Tensor) -> None:
        with torch.no_grad():
            self.embedding_bag.weight[0].copy_(self._validate_vector(value))

    def _validate_key(self, key: str) -> str:
        if not isinstance(key, str):
            raise TypeError("keys must be strings")
        if not key:
            raise ValueError("keys must not be empty")
        return key

    def _validate_vector(self, value: Tensor) -> Tensor:
        if not isinstance(value, Tensor):
            value = torch.as_tensor(value)
        if value.shape != (self.embedding_dim,):
            raise ValueError(f"embedding must have shape ({self.embedding_dim},)")
        return value.to(device=self.embedding_bag.weight.device, dtype=self.embedding_bag.weight.dtype)

    def _resize(self) -> None:
        old = self.embedding_bag
        new = nn.EmbeddingBag(
            old.num_embeddings + 1,
            self.embedding_dim,
            mode=self.mode,
            _weight=torch.empty(
                old.num_embeddings + 1,
                self.embedding_dim,
                device=old.weight.device,
                dtype=old.weight.dtype,
            ),
        )
        with torch.no_grad():
            new.weight[:-1].copy_(old.weight)
            nn.init.normal_(new.weight[-1], std=0.02)
        self.embedding_bag = new

    def add(self, key: str, value: Tensor | None = None) -> Tensor:
        """Add ``key`` and return its embedding.

        If the key already exists, ``value`` updates it in place when given.
        New entries are initialized randomly unless an embedding is supplied.
        """
        key = self._validate_key(key)
        if key in self._indices:
            if value is not None:
                self[key] = value
            return self[key]
        self._resize()
        index = self.embedding_bag.num_embeddings - 1
        self._indices[key] = index
        if value is not None:
            with torch.no_grad():
                self.embedding_bag.weight[index].copy_(self._validate_vector(value))
        return self[key]

    @overload
    def __getitem__(self, key: str) -> Tensor: ...

    @overload
    def __getitem__(self, key: Sequence[str]) -> Tensor: ...

    def __getitem__(self, key: str | Sequence[str]) -> Tensor:
        if not isinstance(key, str):
            # index_select preserves order and duplicates while avoiding a
            # Python loop over the embedding dimension.
            return self.embedding_bag.weight.index_select(0, self._indices_for(key))
        key = self._validate_key(key)
        index = self._indices.get(key, 0)
        return self.embedding_bag.weight[index]

    def __setitem__(self, key: str, value: Tensor) -> None:
        key = self._validate_key(key)
        if key not in self._indices:
            self.add(key, value)
            return
        with torch.no_grad():
            self.embedding_bag.weight[self._indices[key]].copy_(self._validate_vector(value))

    def __delitem__(self, key: str) -> None:
        key = self._validate_key(key)
        if key not in self._indices:
            raise KeyError(key)
        del self._indices[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)

    def _indices_for(self, keys: Sequence[str]) -> Tensor:
        return torch.tensor(
            [self._indices.get(self._validate_key(key), 0) for key in keys],
            dtype=torch.long,
            device=self.embedding_bag.weight.device,
        )

    def forward(self, bags: Sequence[str] | Sequence[Sequence[str]]) -> Tensor:
        """Return a pooled embedding for one bag or a batch of bags."""
        if not bags:
            raise ValueError("bags must not be empty")
        first = bags[0]
        if isinstance(first, str):
            indices = self._indices_for(bags)  # type: ignore[arg-type]
            offsets = torch.zeros(1, dtype=torch.long, device=indices.device)
            return self.embedding_bag(indices, offsets).squeeze(0)

        nested = [list(bag) for bag in bags]  # type: ignore[arg-type]
        if any(not bag for bag in nested):
            raise ValueError("bags must not contain empty bags")
        flat = [key for bag in nested for key in bag]
        offsets = torch.tensor(
            [0, *(sum(len(previous) for previous in nested[:i]) for i in range(1, len(nested)))],
            dtype=torch.long,
            device=self.embedding_bag.weight.device,
        )
        return self.embedding_bag(self._indices_for(flat), offsets)