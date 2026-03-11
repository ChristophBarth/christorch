from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Callable, Iterator

import numpy as np

from ..tensor import Tensor
from .dataset import Dataset
from .sampler import RandomSampler, Sampler, SequentialSampler


def _is_sequence_like(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def default_collate(batch: list[Any]) -> Any:
    """
    Collate a list of samples into one mini-batch.

    Supported inputs:

    - ``Tensor`` objects (stacked along dim 0)
    - ``numpy.ndarray`` (stacked and wrapped as ``Tensor``)
    - numeric scalars (converted to ``Tensor``)
    - mappings/dicts (collated per key)
    - sequences (collated position-wise)

    Unknown types are returned as a plain list.
    """
    if len(batch) == 0:
        raise ValueError('batch must not be empty')

    first = batch[0]

    if isinstance(first, Tensor):
        stacked = np.stack([item.data for item in batch], axis=0)
        return Tensor(stacked)

    if isinstance(first, np.ndarray):
        return Tensor(np.stack(batch, axis=0))

    if isinstance(first, (int, float, np.number, bool)):
        return Tensor(np.asarray(batch))

    if isinstance(first, Mapping):
        return {key: default_collate([item[key] for item in batch]) for key in first}

    if _is_sequence_like(first):
        transposed = zip(*batch, strict=True)
        collated = [default_collate(list(items)) for items in transposed]
        return type(first)(collated) if isinstance(first, tuple) else collated

    return batch


class DataLoader:
    """
    Mini-batch loader for map-style datasets.

    Parameters
    ----------
    dataset:
        Source dataset implementing ``__len__`` and ``__getitem__``.
    batch_size:
        Number of samples per yielded batch.
    shuffle:
        If ``True``, uses ``RandomSampler`` when ``sampler`` is not provided.
    drop_last:
        If ``True``, drops the final incomplete batch.
    collate_fn:
        Function that combines a list of samples into a batch object.
    sampler:
        Optional sampler controlling index order. Cannot be used together with
        ``shuffle=True``.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] = default_collate,
        sampler: Sampler | None = None,
    ):
        if batch_size <= 0:
            raise ValueError('batch_size must be > 0')
        if sampler is not None and shuffle:
            raise ValueError('shuffle must be False when sampler is provided')

        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.sampler = (
            sampler if sampler is not None else (RandomSampler(dataset) if shuffle else SequentialSampler(dataset))
        )

    def __iter__(self) -> Iterator[Any]:
        """Yield batches produced from dataset samples in sampler order."""
        batch = []
        for index in self.sampler:
            batch.append(self.dataset[index])
            if len(batch) == self.batch_size:
                yield self.collate_fn(batch)
                batch = []

        if batch and not self.drop_last:
            yield self.collate_fn(batch)

    def __len__(self) -> int:
        """Return number of batches produced by this loader."""
        n = len(self.sampler)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size
