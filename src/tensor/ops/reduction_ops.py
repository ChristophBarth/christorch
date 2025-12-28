from typing import Optional, Tuple, Union

import numpy as np

from ..op import OP


class Sum(OP):
    @staticmethod
    def forward(
        a: np.ndarray, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False
    ) -> np.ndarray:
        return a.sum(axis=axis, keepdims=keepdims)

    @staticmethod
    def backward():
        raise NotImplementedError
