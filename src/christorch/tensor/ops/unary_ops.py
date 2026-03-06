import numpy as np

from ..op import OP, AutogradContext


class Exp(OP):
    """Elementwise exponential."""

    @staticmethod
    def kernel(a: np.ndarray):
        """Compute ``exp(a)``."""
        return np.exp(a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        """Tracked forward pass storing output for efficient backward."""
        out = Exp.kernel(a)
        autograd_ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate through exponential."""
        return (autograd_ctx.saved[0] * grad_in,)


class Log(OP):
    """Elementwise natural logarithm."""

    @staticmethod
    def kernel(a: np.ndarray):
        """Compute ``log(a)``."""
        return np.log(a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        """Tracked forward pass for logarithm."""
        return Log.kernel(a)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate through logarithm."""
        a = autograd_ctx.parents[0].data
        return (grad_in / a,)


class Abs(OP):
    """Elementwise absolute value."""

    @staticmethod
    def kernel(a: np.ndarray):
        """Compute ``abs(a)``."""
        return np.abs(a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        """Tracked forward pass for absolute value."""
        return Abs.kernel(a)

    # TODO: check if return shape matches here! think it should be tuple
    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate with sign-based subgradient."""
        a = autograd_ctx.parents[0].data
        return (grad_in * np.sign(a),)


class ReLu(OP):
    """Elementwise ReLU activation."""

    @staticmethod
    def kernel(a: np.ndarray):
        """Compute ``max(a, 0)`` elementwise."""
        return np.maximum(a, 0)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        """Tracked forward pass for ReLU."""
        return ReLu.kernel(a)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate through ReLU using zero derivative for non-positive inputs."""
        a = autograd_ctx.parents[0].data
        return (grad_in * (a > 0),)


class LeakyReLu(OP):
    """Elementwise LeakyReLU activation."""

    @staticmethod
    def kernel(a: np.ndarray, negative_slope: float = 0.01):
        """Compute LeakyReLU with slope ``negative_slope`` for negative values."""
        return np.where(a > 0, a, negative_slope * a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, negative_slope: float = 0.01) -> np.ndarray:
        """Tracked forward pass storing ``negative_slope`` for backward."""
        autograd_ctx.save_for_backward(negative_slope)
        return LeakyReLu.kernel(a, negative_slope=negative_slope)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate through LeakyReLU."""
        a = autograd_ctx.parents[0].data
        negative_slope = autograd_ctx.saved[0]
        grad = np.where(a > 0, 1.0, negative_slope)
        return (grad_in * grad,)


class Tanh(OP):
    """Elementwise hyperbolic tangent."""

    @staticmethod
    def kernel(a: np.ndarray):
        """Compute ``tanh(a)``."""
        return np.tanh(a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        """Tracked forward pass storing output for stable backward."""
        out = Tanh.kernel(a)
        autograd_ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate through tanh."""
        y = autograd_ctx.saved[0]

        return (grad_in * (1 - y**2),)


# TODO: maybe make this work multiple axis
class Softmax(OP):
    """Softmax along a specified axis."""

    @staticmethod
    def kernel(x: np.ndarray, axis: int = -1):
        """Compute numerically stable softmax along ``axis``."""
        x_max = np.max(x, axis=axis, keepdims=True)
        exp_z = np.exp(x - x_max)
        y = exp_z / np.sum(exp_z, axis=axis, keepdims=True)
        return y

    @staticmethod
    def forward(autograd_ctx: AutogradContext, x: np.ndarray, axis: int = -1):
        """Tracked forward pass storing output and axis for backward."""
        y = Softmax.kernel(x, axis=axis)
        autograd_ctx.save_for_backward(y, axis)
        return y

    # TODO: check if return shape matches here! think it should be tuple
    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Vector-Jacobian product for softmax."""
        y, axis = autograd_ctx.saved

        dot = np.sum(grad_in * y, axis=axis, keepdims=True)
        return (y * (grad_in - dot),)


# TODO: make this work nicely with axis (maybe support multiple axis)
class Sigmoid(OP):
    """Elementwise sigmoid activation."""

    @staticmethod
    def kernel(x: np.ndarray):
        """Compute numerically stable sigmoid."""
        # Numerically stable sigmoid
        # For x >= 0: 1 / (1 + exp(-x))
        # For x < 0:  exp(x) / (1 + exp(x))  (avoids overflow of exp(-x))
        y = np.empty_like(x, dtype=np.float64 if x.dtype == np.float32 else x.dtype)

        pos = x >= 0
        neg = ~pos

        y[pos] = 1.0 / (1.0 + np.exp(-x[pos]))

        exp_x = np.exp(x[neg])
        y[neg] = exp_x / (1.0 + exp_x)

        return y

    @staticmethod
    def forward(autograd_ctx: AutogradContext, x: np.ndarray):
        """Tracked forward pass storing output for backward."""
        y = Sigmoid.kernel(x)
        autograd_ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Backpropagate through sigmoid."""
        (y,) = autograd_ctx.saved
        dx = grad_in * y * (1.0 - y)
        return (dx,)


class GetItem(OP):
    """Tensor indexing/slicing operation."""

    @staticmethod
    def kernel(a: np.ndarray, idx=None):
        """Return ``a[idx]``."""
        return a[idx]

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, idx=None) -> np.ndarray:
        """Tracked forward pass storing index and source shape."""
        autograd_ctx.save_for_backward(idx, a.shape)
        return GetItem.kernel(a, idx=idx)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        """Scatter gradient back into source shape, handling repeated indices."""
        idx, a_shape = autograd_ctx.saved
        grad_a = np.zeros(a_shape, dtype=grad_in.dtype)

        # Use add.at to correctly handle repeated indices (important for advanced indexing / masks).
        np.add.at(grad_a, idx, grad_in)

        return (grad_a,)
