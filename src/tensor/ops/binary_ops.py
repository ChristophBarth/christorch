import numpy as np

from ..op import OP


class Add(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a + b

    @staticmethod
    def backward():
        raise NotImplementedError


# TODO: maybe better to define this as a + (-1 * b)
class Sub(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a - b

    @staticmethod
    def backward():
        raise NotImplementedError


class Mul(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a * b

    @staticmethod
    def backward():
        raise NotImplementedError


class Truediv(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a / b

    @staticmethod
    def backward():
        raise NotImplementedError


class Matmul(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    @staticmethod
    def backward():
        raise NotImplementedError
