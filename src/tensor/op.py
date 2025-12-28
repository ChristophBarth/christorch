from typing import TYPE_CHECKING, Union

import numpy as np

from .context_recording_grad import is_recording_grad

if TYPE_CHECKING:
    from .tensor import Tensor  # for type hints only

ArrayLike = Union['Tensor', np.ndarray, float, int, bool, list, tuple]


class OP:
    @classmethod
    def apply(cls, *args, **kwargs):
        # local import necessary to avoid circular import
        from .tensor import Tensor

        def to_tensor(x: ArrayLike) -> 'Tensor':
            return x if isinstance(x, Tensor) else Tensor(x)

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
