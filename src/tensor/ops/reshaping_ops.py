import numpy as np

from ..op import OP


class Transpose(OP):
    @staticmethod
    def forward(a: np.ndarray, *axes: int):
        return a.transpose(*axes)

    @staticmethod
    def backward():
        raise NotImplementedError


class Reshape(OP):
    @staticmethod
    def forward(a: np.ndarray, *shape: int):
        return a.reshape(*shape)

    @staticmethod
    def backward():
        raise NotImplementedError
