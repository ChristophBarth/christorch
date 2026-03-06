from ...tensor import Tensor
from ..functional import leaky_relu, relu, sigmoid, softmax, tanh
from ..module import Module


class ReLU(Module):
    """Module wrapper for ReLU activation."""

    def forward(self, x: Tensor):
        """Apply ReLU elementwise."""
        return relu(x)


class LeakyReLU(Module):
    """Module wrapper for LeakyReLU activation."""

    def __init__(self, negative_slope: float = 0.01):
        super().__init__()

        self.negative_slope = negative_slope

    def forward(self, x: Tensor):
        """Apply LeakyReLU elementwise."""
        return leaky_relu(x, negative_slope=self.negative_slope)


class Tanh(Module):
    """Module wrapper for tanh activation."""

    def forward(self, x: Tensor):
        """Apply tanh elementwise."""
        return tanh(x)


class Softmax(Module):
    """Module wrapper for softmax activation."""

    def __init__(self, axis=-1):
        super().__init__()
        self.axis = axis

    def forward(self, x: Tensor):
        """Apply softmax along the configured axis."""
        return softmax(x, axis=self.axis)


class Sigmoid(Module):
    """Module wrapper for sigmoid activation."""

    def forward(self, x: Tensor):
        """Apply sigmoid elementwise."""
        return sigmoid(x)
