import numpy as np

from ..op import OP, AutogradContext, _unbroadcast


class Add(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a + b

    @staticmethod
    def backward(grad_in: np.ndarray, autograd_ctx: AutogradContext):
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data

        return (_unbroadcast(grad_in, a.shape), _unbroadcast(grad_in, b.shape))


# TODO: maybe better to define this as a + (-1 * b)
class Sub(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a - b

    @staticmethod
    def backward(grad_in: np.ndarray, autograd_ctx: AutogradContext):
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (_unbroadcast(grad_in, a.shape), -_unbroadcast(grad_in, b.shape))


class Mul(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a * b

    @staticmethod
    def backward(grad_in: np.ndarray, autograd_ctx: AutogradContext):
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (_unbroadcast(b * grad_in, a.shape), _unbroadcast(a * grad_in, b.shape))


class Truediv(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a / b

    @staticmethod
    def backward(grad_in: np.ndarray, autograd_ctx: AutogradContext):
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (_unbroadcast(grad_in / b, a.shape), _unbroadcast(-a / (b**2) * grad_in, b.shape))


class Matmul(OP):
    @staticmethod
    def forward(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    @staticmethod
    def backward(grad_in: np.ndarray, autograd_ctx: AutogradContext):
        # TODO: only sure about this implementation for 2d matrices
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (grad_in @ a.T, b.T @ grad_in)
