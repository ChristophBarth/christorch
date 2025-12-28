import numpy as np

from ..op import OP


class Exp(OP):
    @staticmethod
    def forward(a: np.ndarray) -> np.ndarray:
        return np.exp(a)

    @staticmethod
    def backward():
        raise NotImplementedError


class Log(OP):
    @staticmethod
    def forward(a: np.ndarray) -> np.ndarray:
        return np.log(a)

    @staticmethod
    def backward():
        raise NotImplementedError


class ReLu(OP):
    @staticmethod
    def forward(a: np.ndarray) -> np.ndarray:
        return np.maximum(a, 0)

    @staticmethod
    def backward():
        raise NotImplementedError
