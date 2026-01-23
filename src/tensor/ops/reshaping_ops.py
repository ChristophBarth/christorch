import numpy as np

from ..op import OP, AutogradContext


class Transpose(OP):
    @staticmethod
    def kernel(a: np.ndarray, axes: tuple[int, ...] = ()):
        return a.transpose(*axes)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, axes: tuple[int, ...] = ()):
        used_axes = axes if len(axes) > 0 else tuple(reversed(range(a.ndim)))
        autograd_ctx.save_for_backward(used_axes)
        return Transpose.kernel(a, axes=axes)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        axes = autograd_ctx.saved[0]
        ndim = autograd_ctx.parents[0].ndim

        inv_axes = [0] * ndim
        for i, ax in enumerate(axes):
            inv_axes[ax] = i

        return (grad_in.transpose(*inv_axes),)


class Reshape(OP):
    @staticmethod
    def kernel(a: np.ndarray, shape: tuple[int, ...] = ()):
        return a.reshape(*shape)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, shape: tuple[int, ...] = ()):
        return Reshape.kernel(a, shape=shape)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        in_shape = autograd_ctx.parents[0].shape
        return (grad_in.reshape(in_shape),)
