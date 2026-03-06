from typing import Optional, Tuple, Union

import numpy as np

from ...utils.utils import _normalize_axis
from ..op import OP, AutogradContext


class Sum(OP):
    """Summation reduction over one or multiple axes."""

    @staticmethod
    def kernel(a: np.ndarray, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> np.ndarray:
        """Compute sum over ``axis`` with optional dimension retention."""
        return a.sum(axis=axis, keepdims=keepdims)

    @staticmethod
    def forward(
        autograd_ctx: AutogradContext,
        a: np.ndarray,
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> np.ndarray:
        """Tracked forward pass storing axis metadata for backward."""
        autograd_ctx.save_for_backward(axis, keepdims)
        return Sum.kernel(a, axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Broadcast incoming gradient back to the input shape."""
        axis, keepdims = autograd_ctx.saved
        in_shape = autograd_ctx.parents[0].shape

        if axis is None:
            return (np.broadcast_to(grad_in, in_shape),)

        axis = _normalize_axis(axis, len(in_shape))
        if not keepdims:
            # expand in descending order so indices don't shift
            for ax in sorted(axis, reverse=True):
                grad_in = np.expand_dims(grad_in, axis=ax)

        return (np.broadcast_to(grad_in, in_shape),)


class Max(OP):
    """Maximum reduction over one or multiple axes."""

    @staticmethod
    def kernel(a: np.ndarray, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = True) -> np.ndarray:
        """Compute max over ``axis`` with optional dimension retention."""
        return a.max(axis=axis, keepdims=keepdims)

    @staticmethod
    def forward(
        autograd_ctx: AutogradContext, a: np.ndarray, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims=True
    ):
        """Tracked forward pass storing axis metadata for backward."""
        autograd_ctx.save_for_backward(axis, keepdims)
        return Max.kernel(a, axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate to maximal entries, splitting gradients across ties."""
        axis, keepdims = autograd_ctx.saved
        a = autograd_ctx.parents[0].data

        # Normalize axis
        axis = _normalize_axis(axis, a.ndim)

        # No reduction → gradient passes through unchanged
        if axis is None:
            return (grad_in,)

        # Compute max with keepdims=True for broadcasting
        max_keep = a.max(axis=axis, keepdims=True)

        # Expand grad_in if keepdims=False
        g = grad_in
        if not keepdims:
            for ax in sorted(axis):
                g = np.expand_dims(g, ax)

        # Mask where input equals max
        mask = a == max_keep

        # Handle ties: split gradient evenly
        count = mask.sum(axis=axis, keepdims=True)

        return (mask * (g / count),)
