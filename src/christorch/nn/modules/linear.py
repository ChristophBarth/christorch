import numpy as np

from ..module import Module
from ..parameter import Parameter


class Linear(Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        # PyTorch-style: weight shape (out_features, in_features)
        self.weight = Parameter.randn(out_dim, in_dim, requires_grad=True)
        self.bias = Parameter.randn(out_dim, requires_grad=True) if bias else None

    def forward(self, x: np.ndarray) -> np.ndarray:
        # x: (batch, in_dim)
        # weight.T: (in_dim, out_dim)
        y = x @ self.weight.T  # -> (batch, out_dim)
        if self.bias is not None:
            y = y + self.bias  # broadcasts over batch dim
        return y


# TODO: Convolution
# TODO: RNN
