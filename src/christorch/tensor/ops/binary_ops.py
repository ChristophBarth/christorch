import numpy as np

from christorch.utils.utils import _unbroadcast

from ..op import OP, AutogradContext


class Add(OP):
    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray, *, alpha: float = 1.0) -> np.ndarray:
        return a + alpha * b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return Add.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data

        return (_unbroadcast(grad_in, a.shape), _unbroadcast(grad_in, b.shape))


# TODO: maybe define this as a + (-1 * b) instead?
class Sub(OP):
    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray, *, alpha: float = 1.0) -> np.ndarray:
        return a - alpha * b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return Sub.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (_unbroadcast(grad_in, a.shape), -_unbroadcast(grad_in, b.shape))


class Mul(OP):
    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a * b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return Mul.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return _unbroadcast(b * grad_in, a.shape), _unbroadcast(a * grad_in, b.shape)


class Truediv(OP):
    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a / b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return Truediv.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (_unbroadcast(grad_in / b, a.shape), _unbroadcast(-a / (b**2) * grad_in, b.shape))


class Matmul(OP):
    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return Matmul.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        # TODO: only sure about this implementation for 2d matrices
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (grad_in @ b.T, a.T @ grad_in)


class Pow(OP):
    @staticmethod
    def kernel(a: np.ndarray, exponent: float = 0.0) -> np.ndarray:
        return a**exponent

    # TODO: think about wether  exponent = 0 is a good standard here?
    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, exponent: float = 0.0) -> np.ndarray:
        if not np.isscalar(exponent):
            raise ValueError(f'Pow only implemented for scalar exponentes - got {exponent}')

        autograd_ctx.save_for_backward(exponent)
        return Pow.kernel(a, exponent=exponent)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        exponent = autograd_ctx.saved[0]
        a = autograd_ctx.parents[0].data
        return (exponent * (a ** (exponent - 1)) * grad_in,)
