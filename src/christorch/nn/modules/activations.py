from christorch.tensor import Tensor

from ..functional import leaky_relu, relu, sigmoid, softmax, tanh
from ..module import Module


class ReLU(Module):
    def forward(self, x: Tensor):
        return relu(x)


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01):
        super().__init__()

        self.negative_slope = negative_slope

    def forward(self, x: Tensor):
        return leaky_relu(x, negative_slope=self.negative_slope)


class Tanh(Module):
    def forward(self, x: Tensor):
        return tanh(x)


class Softmax(Module):
    def __init__(self, axis=-1):
        super().__init__()
        self.axis = axis

    def forward(self, x: Tensor):
        return softmax(x, axis=self.axis)


class Sigmoid(Module):
    def forward(self, x: Tensor):
        return sigmoid(x)
