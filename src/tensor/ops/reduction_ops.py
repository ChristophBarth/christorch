from typing import Optional, Tuple, Union

import numpy as np

from ..op import OP, AutogradContext
from ..tensor import _normalize_axis


class Sum(OP):
    @staticmethod
    def forward(
        autograd_ctx: AutogradContext,
        a: np.ndarray,
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> np.ndarray:
        autograd_ctx.save_for_backward(axis, keepdims)
        return a.sum(axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        axis, keepdims = autograd_ctx.saved
        in_shape = autograd_ctx.parents[0].shape

        if axis is None:
            return np.broadcast_to(grad_in, in_shape)

        axis = _normalize_axis(axis, len(in_shape))
        if not keepdims:
            for ax in sorted(axis):
                grad_in = np.expand_dims(grad_in, axis=ax)

        return np.broadcast_to(grad_in, in_shape)
