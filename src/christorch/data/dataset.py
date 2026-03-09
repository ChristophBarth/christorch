from __future__ import annotations

from bisect import bisect_right
from typing import Any, Iterable, Sequence

import numpy as np

from ..tensor import Tensor


class Dataset:
    """Map-style dataset interface, compatible with DataLoader."""

    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class TensorDataset(Dataset):
    """Dataset wrapping tensors that share the same first dimension."""

    def __init__(self, *tensors: Tensor):
        if len(tensors) == 0:
            raise ValueError('TensorDataset requires at least one tensor')

        first_dim = tensors[0].shape[0]
        for tensor in tensors:
            if tensor.shape[0] != first_dim:
                raise ValueError('All tensors must have the same size in dimension 0')
        self.tensors = tensors

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        return tuple(tensor[index] for tensor in self.tensors)

    def __len__(self) -> int:
        return self.tensors[0].shape[0]


class Subset(Dataset):
    """Subset view over a dataset at selected indices."""

    def __init__(self, dataset: Dataset, indices: Sequence[int]):
        self.dataset = dataset
        self.indices = list(indices)

    def __getitem__(self, index: int) -> Any:
        return self.dataset[self.indices[index]]

    def __len__(self) -> int:
        return len(self.indices)


class ConcatDataset(Dataset):
    """Concatenate multiple datasets into a single indexable dataset."""

    def __init__(self, datasets: Iterable[Dataset]):
        self.datasets = list(datasets)
        if len(self.datasets) == 0:
            raise ValueError('ConcatDataset requires at least one dataset')

        self.cumulative_sizes = []
        running = 0
        for dataset in self.datasets:
            running += len(dataset)
            self.cumulative_sizes.append(running)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1]

    def __getitem__(self, index: int) -> Any:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError('ConcatDataset index out of range')

        dataset_idx = bisect_right(self.cumulative_sizes, index)
        sample_idx = index if dataset_idx == 0 else index - self.cumulative_sizes[dataset_idx - 1]
        return self.datasets[dataset_idx][sample_idx]


def random_split(
    dataset: Dataset,
    lengths: Sequence[int | float],
    seed: int | None = None,
) -> list[Subset]:
    """
    Randomly split dataset into non-overlapping subsets.

    `lengths` can be either:
    - Integer lengths that sum to ``len(dataset)``
    - Float fractions that sum to 1.0
    """
    n = len(dataset)
    if len(lengths) == 0:
        raise ValueError('lengths must not be empty')

    if all(isinstance(length, float) for length in lengths):
        fractions = np.asarray(lengths, dtype=float)
        if not np.isclose(fractions.sum(), 1.0):
            raise ValueError('Float lengths must sum to 1.0')

        split_lengths = np.floor(fractions * n).astype(int)
        remainder = n - int(split_lengths.sum())
        split_lengths[:remainder] += 1
        lengths = split_lengths.tolist()
    else:
        lengths = [int(length) for length in lengths]

    if sum(lengths) != n:
        raise ValueError('Sum of split lengths must match dataset length')

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n).tolist()

    splits = []
    start = 0
    for length in lengths:
        end = start + length
        splits.append(Subset(dataset, indices[start:end]))
        start = end
    return splits
