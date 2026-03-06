from __future__ import annotations

from typing import TYPE_CHECKING, Union

import numpy as np

if TYPE_CHECKING:
    from ..tensor import Tensor

ArrayLike = Union['Tensor', np.ndarray, float, int, bool, list, tuple]


def _unbroadcast(x: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """
    :param x: np.ndarray in the broadcasted dimension (usually the incoming grad)
    :param target_shape: original shape, x was broadcasted from

    Reduce a broadcasted gradient back to `target_shape` (usually the input shape).

    Sums `x` over all axes that were broadcasted in the forward pass
    (i.e. where the original dimension was 1).
    """

    if x.shape == target_shape:
        return x

    # pad target shape with leading ones
    ndiff = x.ndim - len(target_shape)
    if ndiff < 0:
        raise ValueError(f"Can't unbroadcast {x.shape} to larger target {target_shape}")

    padded_target_shape = (1,) * ndiff + target_shape

    # reduce axes where target was broadcast (dim=1)
    axes = tuple(
        i
        for i, (target_dim, x_dim) in enumerate(zip(padded_target_shape, x.shape, strict=True))
        if target_dim == 1 and x_dim != 1
    )
    if axes:
        x = x.sum(axis=axes, keepdims=True)

    # reshape back to original target shape
    return x.reshape(padded_target_shape).reshape(target_shape)


def _normalize_axis(axis, ndim):
    """Normalize axis input to a tuple of non-negative unique indices."""
    if axis is None:
        return None
    if isinstance(axis, int):
        axis = (axis,)

    out = []
    for ax in axis:
        if not (-ndim <= ax < ndim):
            raise IndexError(f'axis {ax} is out of bounds for array of dimension {ndim}')
        out.append(ax % ndim)

    out = tuple(out)
    if len(set(out)) != len(out):
        raise ValueError(f'duplicate axes in {out}')
    return out
