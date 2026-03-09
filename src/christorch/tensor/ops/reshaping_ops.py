import numpy as np

from ..op import OP, AutogradContext


class Transpose(OP):
    """Axis permutation operation."""

    @staticmethod
    def kernel(a: np.ndarray, axes: tuple[int, ...] = ()):
        """Return ``a`` with permuted axes."""
        return a.transpose(*axes)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, axes: tuple[int, ...] = ()):
        """Tracked forward pass storing effective axis permutation."""
        used_axes = axes if len(axes) > 0 else tuple(reversed(range(a.ndim)))
        autograd_ctx.save_for_backward(used_axes)
        return Transpose.kernel(a, axes=axes)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Invert the axis permutation for backpropagation."""
        axes = autograd_ctx.saved[0]
        ndim = autograd_ctx.parents[0].ndim

        inv_axes = [0] * ndim
        for i, ax in enumerate(axes):
            inv_axes[ax] = i

        return (grad_in.transpose(*inv_axes),)


class Reshape(OP):
    """Shape transformation that preserves element order."""

    @staticmethod
    def kernel(a: np.ndarray, shape: tuple[int, ...] = ()):
        """Return ``a`` reshaped to ``shape``."""
        return a.reshape(*shape)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, shape: tuple[int, ...] = ()):
        """Tracked forward pass for reshape."""
        return Reshape.kernel(a, shape=shape)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Reshape incoming gradient back to input shape."""
        in_shape = autograd_ctx.parents[0].shape
        return (grad_in.reshape(in_shape),)
