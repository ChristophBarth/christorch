from typing import Tuple

from ...tensor import Tensor
from ..functional import flatten, reshape
from ..module import Module


class Reshape(Module):
    """Module wrapper for Reshaping Tensors."""

    def __init__(self, shape: Tuple[int]):
        super().__init__()
        self.shape = shape

    def forward(self, x: Tensor):
        """Apply ReLU elementwise."""
        return reshape(x, self.shape)


class Flatten(Module):
    """Module wrapper for Reshaping Tensors."""

    def __init__(self, start_dim: int = 1, end_dim: int = -1):
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x: Tensor):
        """Apply ReLU elementwise."""
        return flatten(x, self.start_dim, self.end_dim)
