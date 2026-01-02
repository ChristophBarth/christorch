from tensor import Tensor

from ..functional import leaky_relu, relu, tanh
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
