from tensor import Tensor

from ..module import Module


class ReLU(Module):
    def forward(self, x: Tensor):
        return x.relu()


# TODO: leaky relu
# TODO: tanh
# TODO: softmax
# TODO: sigmoid
