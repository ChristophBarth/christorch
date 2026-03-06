from ...tensor import Tensor
from ...tensor.ops import LeakyReLu, Sigmoid, Softmax, Tanh


def relu(x: Tensor) -> Tensor:
    """Apply ReLU elementwise."""
    return x.relu()


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    """Apply LeakyReLU elementwise."""
    return LeakyReLu.apply(x, negative_slope=negative_slope)


def tanh(x: Tensor) -> Tensor:
    """Apply tanh elementwise."""
    return Tanh.apply(x)


def softmax(x: Tensor, axis=-1) -> Tensor:
    """Apply softmax along ``axis``."""
    return Softmax.apply(x, axis=axis)


def sigmoid(x: Tensor) -> Tensor:
    """Apply sigmoid elementwise."""
    return Sigmoid.apply(x)
