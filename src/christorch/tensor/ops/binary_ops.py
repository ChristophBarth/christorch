import numpy as np

from ...utils.utils import _unbroadcast
from ..op import OP, AutogradContext


class Add(OP):
    """Elementwise addition with optional scalar scaling for the second operand."""

    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray, *, alpha: float = 1.0) -> np.ndarray:
        """Compute ``a + alpha * b``."""
        return a + alpha * b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Tracked forward pass for addition."""
        return Add.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Propagate gradient to both operands with unbroadcasting."""
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data

        return (_unbroadcast(grad_in, a.shape), _unbroadcast(grad_in, b.shape))


# TODO: maybe define this as a + (-1 * b) instead?
class Sub(OP):
    """Elementwise subtraction with optional scalar scaling for the second operand."""

    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray, *, alpha: float = 1.0) -> np.ndarray:
        """Compute ``a - alpha * b``."""
        return a - alpha * b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Tracked forward pass for subtraction."""
        return Sub.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Propagate gradients with sign change on the second operand."""
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (_unbroadcast(grad_in, a.shape), -_unbroadcast(grad_in, b.shape))


class Mul(OP):
    """Elementwise multiplication."""

    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compute ``a * b``."""
        return a * b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Tracked forward pass for multiplication."""
        return Mul.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Apply product rule and unbroadcast to input shapes."""
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return _unbroadcast(b * grad_in, a.shape), _unbroadcast(a * grad_in, b.shape)


class Truediv(OP):
    """Elementwise true division."""

    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compute ``a / b``."""
        return a / b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Tracked forward pass for division."""
        return Truediv.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate through ``a / b`` and unbroadcast results."""
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (_unbroadcast(grad_in / b, a.shape), _unbroadcast(-a / (b**2) * grad_in, b.shape))


class Matmul(OP):
    """Matrix multiplication operation."""

    @staticmethod
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compute ``a @ b``."""
        return a @ b

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Tracked forward pass for matrix multiplication."""
        return Matmul.kernel(a, b)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backward rule for 2D matrix multiplication."""
        # TODO: only sure about this implementation for 2d matrices
        a = autograd_ctx.parents[0].data
        b = autograd_ctx.parents[1].data
        return (grad_in @ b.T, a.T @ grad_in)


class Pow(OP):
    """Elementwise power with scalar exponent."""

    @staticmethod
    def kernel(a: np.ndarray, exponent: float = 0.0) -> np.ndarray:
        """Compute ``a ** exponent``."""
        return a**exponent

    # TODO: think about wether  exponent = 0 is a good standard here?
    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, exponent: float = 0.0) -> np.ndarray:
        """Tracked forward pass that stores exponent for backward."""
        if not np.isscalar(exponent):
            raise ValueError(f'Pow only implemented for scalar exponentes - got {exponent}')

        autograd_ctx.save_for_backward(exponent)
        return Pow.kernel(a, exponent=exponent)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate through scalar power."""
        exponent = autograd_ctx.saved[0]
        a = autograd_ctx.parents[0].data
        return (exponent * (a ** (exponent - 1)) * grad_in,)
