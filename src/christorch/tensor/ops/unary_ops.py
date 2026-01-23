import numpy as np

from ..op import OP, AutogradContext


class Exp(OP):
    @staticmethod
    def kernel(a: np.ndarray):
        return np.exp(a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        out = Exp.kernel(a)
        autograd_ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        return (autograd_ctx.saved[0] * grad_in,)


class Log(OP):
    @staticmethod
    def kernel(a: np.ndarray):
        return np.log(a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        return Log.kernel(a)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        return (grad_in / a,)


class Abs(OP):
    @staticmethod
    def kernel(a: np.ndarray):
        return np.abs(a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        return Abs.kernel(a)

    # TODO: check if return shape matches here! think it should be tuple
    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        return (grad_in * np.sign(a),)


class ReLu(OP):
    @staticmethod
    def kernel(a: np.ndarray):
        return np.maximum(a, 0)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        return ReLu.kernel(a)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        return (grad_in * (a > 0),)


class LeakyReLu(OP):
    @staticmethod
    def kernel(a: np.ndarray, negative_slope: float = 0.01):
        return np.where(a > 0, a, negative_slope * a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, negative_slope: float = 0.01) -> np.ndarray:
        autograd_ctx.save_for_backward(negative_slope)
        return LeakyReLu.kernel(a, negative_slope=negative_slope)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        negative_slope = autograd_ctx.saved[0]
        grad = np.where(a > 0, 1.0, negative_slope)
        return (grad_in * grad,)


class Tanh(OP):
    @staticmethod
    def kernel(a: np.ndarray):
        return np.tanh(a)

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        out = Tanh.kernel(a)
        autograd_ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        y = autograd_ctx.saved[0]

        return (grad_in * (1 - y**2),)


# TODO: maybe make this work multiple axis
class Softmax(OP):
    @staticmethod
    def kernel(x: np.ndarray, axis: int = -1):
        x_max = np.max(x, axis=axis, keepdims=True)
        exp_z = np.exp(x - x_max)
        y = exp_z / np.sum(exp_z, axis=axis, keepdims=True)
        return y

    @staticmethod
    def forward(autograd_ctx: AutogradContext, x: np.ndarray, axis: int = -1):
        y = Softmax.kernel(x, axis=axis)
        autograd_ctx.save_for_backward(y)
        autograd_ctx.save_for_backward(axis)
        return y

    # TODO: check if return shape matches here! think it should be tuple
    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        y, axis = autograd_ctx.saved

        dot = np.sum(grad_in * y, axis=axis, keepdims=True)
        return y * (grad_in - dot)


# TODO: make this work nicely with axis (maybe support multiple axis)
class Sigmoid(OP):
    @staticmethod
    def kernel(x: np.ndarray):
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
        y = Sigmoid.kernel(x)
        autograd_ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        (y,) = autograd_ctx.saved
        dx = grad_in * y * (1.0 - y)
        return (dx,)


class GetItem(OP):
    @staticmethod
    def kernel(a: np.ndarray, idx=None):
        return a[idx]

    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray, idx=None) -> np.ndarray:
        autograd_ctx.save_for_backward(idx, a.shape)
        return GetItem.kernel(a, idx=idx)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        idx, a_shape = autograd_ctx.saved
        grad_a = np.zeros(a_shape, dtype=grad_in.dtype)

        # Use add.at to correctly handle repeated indices (important for advanced indexing / masks).
        np.add.at(grad_a, idx, grad_in)

        return (grad_a,)
