from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Tuple, Union

import numpy as np

from .context_recording_grad import is_recording_grad

if TYPE_CHECKING:
    from .tensor import Tensor  # for type hints only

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
        i for i, (target_dim, x_dim) in enumerate(zip(padded_target_shape, x.shape)) if target_dim == 1 and x_dim != 1
    )
    if axes:
        x = x.sum(axis=axes, keepdims=True)

    # reshape back to original target shape
    return x.reshape(padded_target_shape).reshape(target_shape)


@dataclass
class AutogradContext:
    parents: Tuple['Tensor', ...]
    saved: Tuple[Any, ...] = ()

    def save_for_backward(self, *items: Any):
        self.saved = items


class OP:
    @classmethod
    def apply(cls, *args, **kwargs):
        # local import necessary to avoid circular import
        from .tensor import Tensor

        def to_tensor(x: ArrayLike) -> 'Tensor':
            return x if isinstance(x, Tensor) else Tensor(x)

        tensors = tuple(to_tensor(a) for a in args)
        autograd_ctx = AutogradContext(parents=tensors)

        out_data = cls.forward(autograd_ctx, *(t.data for t in tensors), **kwargs)

        requires_grad = any(t.requires_grad for t in tensors) and is_recording_grad()
        out = Tensor(out_data, requires_grad=requires_grad)

        if requires_grad:
            out._autograd_ctx = (cls, autograd_ctx)

        return out

    @staticmethod
    def forward(autograd_ctx: AutogradContext, *xs: np.ndarray, **kwargs):
        raise NotImplementedError

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """
        :param grad_in: direction of derivative
        :param autograd_ctx: AutogradContext containing info about parents, shapes... required to compute gradient
        :return: (D_x F(x))(grad_in) where F is the OP
        """
        raise NotImplementedError
