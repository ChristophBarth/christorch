import numpy as np

from ..op import OP


class Add(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a + b

    def backward(self):
        raise NotImplementedError
