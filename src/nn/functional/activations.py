from tensor import Tensor
from tensor.ops import LeakyReLu, Sigmoid, Softmax, Tanh


def relu(x: Tensor) -> Tensor:
    return x.relu()


def leaky_relu(x: Tensor, alpha: float = 0.01):
    return LeakyReLu.apply(x, alpha=alpha)


def tanh(x: Tensor):
    return Tanh.apply(x)


def softmax(x: Tensor, axis=-1):
    return Softmax.apply(x, axis=axis)


def sigmoid(x: Tensor, axis=-1):
    return Sigmoid.apply(x, axis=axis)
