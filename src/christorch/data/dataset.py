from __future__ import annotations

from bisect import bisect_right
from typing import Any, Iterable, Sequence

import numpy as np

from ..tensor import Tensor


class Dataset:
    """
    Base class for map-style datasets.

    Subclasses should implement ``__len__`` and ``__getitem__`` so samples can
    be retrieved by integer index and batched by :class:`christorch.data.DataLoader`.
    """

    def __getitem__(self, index: int) -> Any:
        """Return one sample at ``index``."""
        raise NotImplementedError

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        raise NotImplementedError


class TensorDataset(Dataset):
    """
    Dataset wrapping one or more tensors with a shared leading dimension.

    Parameters
    ----------
    *tensors:
        Tensors where ``tensor.shape[0]`` is identical for all inputs.

    Notes
    -----
    This mirrors the core behavior of ``torch.utils.data.TensorDataset``.
    """

    def __init__(self, *tensors: Tensor):
        if len(tensors) == 0:
            raise ValueError('TensorDataset requires at least one tensor')

        first_dim = tensors[0].shape[0]
        for tensor in tensors:
            if tensor.shape[0] != first_dim:
                raise ValueError('All tensors must have the same size in dimension 0')
        self.tensors = tensors

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        """Return a tuple containing each tensor sliced at ``index``."""
        return tuple(tensor[index] for tensor in self.tensors)

    def __len__(self) -> int:
        """Return the number of rows/samples."""
        return self.tensors[0].shape[0]


class Subset(Dataset):
    """
    Lightweight view over another dataset at selected indices.

    Parameters
    ----------
    dataset:
        Source dataset to index into.
    indices:
        Sequence of integer indices from ``dataset``.
    """

    def __init__(self, dataset: Dataset, indices: Sequence[int]):
        self.dataset = dataset
        self.indices = list(indices)

    def __getitem__(self, index: int) -> Any:
        """Map subset index to source dataset index and return the sample."""
        return self.dataset[self.indices[index]]

    def __len__(self) -> int:
        """Return the subset size."""
        return len(self.indices)


class ConcatDataset(Dataset):
    """
    Concatenate multiple datasets into one indexable dataset.

    Parameters
    ----------
    datasets:
        Iterable of datasets. Global indices are mapped to local dataset indices
        using cumulative sizes.
    """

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
        """Return total size across all child datasets."""
        return self.cumulative_sizes[-1]

    def __getitem__(self, index: int) -> Any:
        """Return the sample at global ``index`` across concatenated datasets."""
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
    Randomly split a dataset into non-overlapping :class:`Subset` instances.

    Parameters
    ----------
    dataset:
        Input dataset to partition.
    lengths:
        Either integer lengths that sum to ``len(dataset)`` or float fractions
        that sum to ``1.0``.
    seed:
        Optional RNG seed for deterministic splits.

    Returns
    -------
    list[Subset]
        Subsets in the same order as ``lengths``.

    Notes
    -----
    For fractional splits, lengths are computed by floor allocation and any
    remainder is distributed to earlier splits.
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
