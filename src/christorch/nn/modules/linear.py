import numpy as np

from ...tensor import Tensor
from ..module import Module
from ..parameter import Parameter


class Linear(Module):
    """
    Fully connected linear layer.

    Parameters are stored in PyTorch-compatible orientation:
    ``weight.shape == (out_dim, in_dim)`` and optional ``bias.shape == (out_dim,)``.
    """

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        # Kaiming-style scaling keeps early activations in a usable range for ReLU MLPs.
        weight = np.random.default_rng().standard_normal((out_dim, in_dim)) * np.sqrt(2.0 / in_dim)
        self.weight = Parameter(weight, requires_grad=True)
        self.bias = Parameter(np.zeros(out_dim), requires_grad=True) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        """Apply ``y = x @ weight.T + bias``."""
        # x: (batch, in_dim)
        # weight.T: (in_dim, out_dim)
        y = x @ self.weight.T  # -> (batch, out_dim)
        if self.bias is not None:
            y = y + self.bias  # broadcasts over batch dim
        return y


# TODO: Convolution
# TODO: RNN
