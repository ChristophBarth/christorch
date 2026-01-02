from tensor import Tensor

from ..functional import leaky_relu, relu, sigmoid, softmax, tanh
from ..module import Module


class ReLU(Module):
    def forward(self, x: Tensor):
        return relu(x)


class LeakyReLU(Module):
    def forward(self, x: Tensor, alpha: float = 0.01):
        leaky_relu(x, alpha=alpha)


class Tanh(Module):
    def forward(self, x: Tensor):
        return tanh(x)


class Softmax(Module):
    def forward(self, x: Tensor, axis=-1):
        return softmax(x, axis=axis)


class Sigmoid(Module):
    def forward(self, x: Tensor, axis=-1):
        return sigmoid(x, axis=axis)
