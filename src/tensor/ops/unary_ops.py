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


class Abs(OP):
    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        return np.abs(a, 0)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        return grad_in * np.sign(a)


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
        autograd_ctx.save_for_backward(a, alpha)
        return np.where(a > 0, a, alpha * a)

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        a = autograd_ctx.parents[0].data
        alpha = autograd_ctx.saved[0]
        grad = np.where(a > 0, 1.0, alpha)
        return (grad_in * grad,)


class Tanh(OP):
    @staticmethod
    def forward(autograd_ctx: AutogradContext, a: np.ndarray) -> np.ndarray:
        out = np.tanh(a)
        autograd_ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        y = autograd_ctx.saved[0]

        return grad_in * (1 - y**2)


# TODO: make this work nicely with axis (maybe support multiple axis)
class Softmax(OP):
    @staticmethod
    def forward(autograd_ctx: AutogradContext, x: np.ndarray, axis: int = -1):
        x_max = np.max(x, axis=axis, keepdims=True)
        exp_z = np.exp(x - x_max)
        y = exp_z / np.sum(exp_z, axis=axis, keepdims=True)
        autograd_ctx.save_for_backward(y)
        autograd_ctx.save_for_backward(axis)
        return y

    @staticmethod
    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        y, axis = autograd_ctx.saved

        dot = np.sum(grad_in * y, axis=axis, keepdims=True)
        return y * (grad_in - dot)


# TODO: make this work nicely with axis (maybe support multiple axis)
class Sigmoid(OP):
    @staticmethod
    def forward(autograd_ctx: AutogradContext, x: np.ndarray(), axis=-1):
        x_max = np.max(x, axis=axis, keepdims=True)
        z = x - x_max
        exp_z = np.exp(z)
        y = exp_z / np.sum(exp_z, axis=axis, keepdims=True)
        autograd_ctx.save_for_backward(y)
        autograd_ctx.save_for_backward(axis)
        return y

    def backward(autograd_ctx: AutogradContext, grad_in: np.ndarray):
        y, axis = autograd_ctx.saved
        dot = np.sum(grad_in * y, axis=axis, keepdims=True)
        dx = y * (grad_in - dot)
        return dx
