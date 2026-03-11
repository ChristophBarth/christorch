from __future__ import annotations

from typing import Iterator

import numpy as np

from .dataset import Dataset


class Sampler:
    """
    Base class for index samplers.

    A sampler yields integer indices used by :class:`christorch.data.DataLoader`
    to decide sample order independently of dataset storage.
    """

    def __iter__(self) -> Iterator[int]:
        """Yield dataset indices."""
        raise NotImplementedError

    def __len__(self) -> int:
        """Return how many indices this sampler yields."""
        raise NotImplementedError


class SequentialSampler(Sampler):
    """
    Yield indices in deterministic ascending order.

    This is the default sampler used when ``shuffle=False``.
    """

    def __init__(self, data_source: Dataset):
        self.data_source = data_source

    def __iter__(self) -> Iterator[int]:
        """Iterate over ``range(len(data_source))``."""
        return iter(range(len(self.data_source)))

    def __len__(self) -> int:
        """Return number of available samples."""
        return len(self.data_source)


class RandomSampler(Sampler):
    """
    Yield a random permutation of dataset indices without replacement.

    Parameters
    ----------
    data_source:
        Dataset whose indices are sampled.
    seed:
        Optional random seed for reproducible order.
    """

    def __init__(self, data_source: Dataset, seed: int | None = None):
        self.data_source = data_source
        self.seed = seed

    def __iter__(self) -> Iterator[int]:
        """Iterate over a random index permutation."""
        rng = np.random.default_rng(self.seed)
        return iter(rng.permutation(len(self.data_source)).tolist())

    def __len__(self) -> int:
        """Return number of sampled elements."""
        return len(self.data_source)
