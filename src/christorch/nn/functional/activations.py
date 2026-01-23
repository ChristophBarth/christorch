from christorch.tensor import Tensor
from christorch.tensor.ops import LeakyReLu, Sigmoid, Softmax, Tanh


def relu(x: Tensor) -> Tensor:
    return x.relu()


def leaky_relu(x: Tensor, negative_slope: float = 0.01):
    return LeakyReLu.apply(x, negative_slope=negative_slope)


def tanh(x: Tensor):
    return Tanh.apply(x)


def softmax(x: Tensor, axis=-1):
    return Softmax.apply(x, axis=axis)


def sigmoid(x: Tensor):
    return Sigmoid.apply(x)
