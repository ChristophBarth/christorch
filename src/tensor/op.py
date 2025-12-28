from typing import Union

import numpy as np

from .context_recording_grad import is_recording_grad
from .tensor import Tensor

ArrayLike = Union['Tensor', np.ndarray, float, int, bool, list, tuple]


def to_tensor(x: ArrayLike) -> 'Tensor':
    return x if isinstance(x, Tensor) else Tensor(x)


class OP:
    @classmethod
    def apply(cls, *args, **kwargs):
        tensors = tuple(to_tensor(a) for a in args)
        out_data = cls.forward(*(t.data for t in tensors), **kwargs)
        out_requires_grad = any(t.requires_grad for t in tensors) and is_recording_grad()
        out = Tensor(out_data, requires_grad=out_requires_grad)

        return out

    @staticmethod
    def forward(*xs: np.ndarray, **kwargs):
        raise NotImplementedError

    @staticmethod
    def backward(grad_out: np.ndarray):
        raise NotImplementedError
