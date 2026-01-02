import numpy as np

from ..op import OP, AutogradContext


class Exp(OP):
    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        out = np.exp(a)
        autograd_ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        return (autograd_ctx.saved[0] * grad_in,)


class Log(OP):
    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        return (np.log(a),)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        return (grad_in / a,)


class ReLu(OP):
    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        return np.maximum(a, 0)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        return (grad_in * (a > 0),)


class LeakyReLu(OP):
    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, alpha: float = 0.01) -> np.ndarray:
        autograd_ctx.save_for_backward(alpha)
        return np.maximum(a, 0)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        alpha = autograd_ctx.saved[0]
        grad = np.where(a > 0, 1.0, alpha)
        return (grad_in * grad,)
