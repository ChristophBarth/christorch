from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Tuple

import numpy as np

from ..utils.utils import ArrayLike
from .context_recording_grad import is_recording_grad

if TYPE_CHECKING:
    from . import Tensor  # for type hints only


@dataclass
class AutogradContext:
    """Context object storing parents and cached values for backward passes."""

    parents: Tuple['Tensor', ...]
    saved: Tuple[Any, ...] = ()

    def save_for_backward(self, *items: Any):
        """Store values needed by ``backward``."""
        self.saved = items


class OP:
    """Base class for differentiable tensor operations."""

    @classmethod
    def apply(cls, *args, **kwargs) -> 'Tensor':
        """
        Execute an operation and create autograd metadata when required.

        Non-tensor inputs are wrapped as ``Tensor``. If any input requires gradients and
        gradient recording is enabled, ``forward`` is used and context is attached to the
        output tensor. Otherwise, ``kernel`` is executed directly.
        """
        # local import necessary to avoid circular import
        from .tensor import Tensor

        def to_tensor(x: ArrayLike) -> 'Tensor':
            return x if isinstance(x, Tensor) else Tensor(x)

        tensors = tuple(to_tensor(a) for a in args)

        requires_grad = any(t.requires_grad for t in tensors) and is_recording_grad()

        if requires_grad:
            autograd_ctx = AutogradContext(parents=tensors)
            out_data = cls.forward(autograd_ctx, *(t.data for t in tensors), **kwargs)
        else:
            out_data = cls.kernel(*(t.data for t in tensors), **kwargs)

        out = Tensor(out_data, requires_grad=requires_grad)

        if requires_grad:
            out._autograd_ctx = (cls, autograd_ctx)

        return out

    @staticmethod
    def kernel(*xs: np.ndarray, **kwargs) -> np.ndarray:
        """Pure forward implementation without autograd context."""
        raise NotImplementedError

    @staticmethod
    def forward(autograd_ctx: AutogradContext, *xs: np.ndarray, **kwargs) -> np.ndarray:
        """Tracked forward implementation that may cache values in ``autograd_ctx``."""
        raise NotImplementedError

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """
        :param grad_in: direction of derivative
        :param autograd_ctx: AutogradContext containing info about parents, shapes... required to compute gradient
        :return: (D_x F(x))(grad_in) where F is the OP
        """
        raise NotImplementedError
