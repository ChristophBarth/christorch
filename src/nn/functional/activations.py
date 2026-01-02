from tensor import Tensor
from tensor.ops import LeakyReLu


def relu(x: Tensor) -> Tensor:
    return x.relu()


def leaky_relu(x: Tensor, alpha: float = 0.01):
    return LeakyReLu.apply(x, alpha=alpha)


# TODO: leaky relu
# TODO: tanh
# TODO: softmax
# TODO: sigmoid
