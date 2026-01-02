from tensor import Tensor

from ..functional import relu
from ..module import Module


class ReLU(Module):
    def forward(self, x: Tensor):
        return relu(x)
