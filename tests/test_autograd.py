# test_autograd.py
# Pytest unit tests for autograd-enabled Tensor

import numpy as np

from tensor import Tensor
from tensor.context_recording_grad import no_grad
from tensor.ops import Add, Exp, Truediv


def _op_cls(op):
    """Helper: normalize stored op to a class for robust comparisons."""
    return op if isinstance(op, type) else op.__class__


def _assert_ctx(t: Tensor, op_cls, parents):
    op, ctx = t._autograd_ctx
    assert _op_cls(op) is op_cls
    assert ctx.parents == parents


def test_build_compute_graph():
    x = Tensor(1)
    y = Tensor(2)
    z = Tensor(3)

    intermediate_1 = x + y
    intermediate_2 = intermediate_1.exp()
    final = z / intermediate_2

    _assert_ctx(final, Truediv, (z, intermediate_2))
    _assert_ctx(intermediate_2, Exp, (intermediate_1,))
    _assert_ctx(intermediate_1, Add, (x, y))

    assert x._autograd_ctx is None
    assert y._autograd_ctx is None
    assert z._autograd_ctx is None


def test_add_matrix_gradient_no_broadcast():
    rng = np.random.default_rng(0)

    a = Tensor.randn(3, 4, 5, seed=42)
    b = Tensor.randn(3, 4, 5, seed=43)
    a.requires_grad = True
    b.requires_grad = True

    c = a + b
    grad_dir = rng.normal(size=a.shape)

    c.backward(grad_dir)

    np.testing.assert_allclose(a.grad, grad_dir)
    np.testing.assert_allclose(b.grad, grad_dir)


def test_add_broadcast_bias_gradient():
    # x: (3,4) + b: (4,) -> (3,4)
    rng = np.random.default_rng(1)

    x = Tensor.randn(3, 4, seed=0)
    b = Tensor.randn(4, seed=1)
    x.requires_grad = True
    b.requires_grad = True

    y = x + b
    grad_out = rng.normal(size=y.shape)

    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out)
    np.testing.assert_allclose(b.grad, grad_out.sum(axis=0))


def test_add_broadcast_column_gradient():
    # x: (3,4) + c: (3,1) -> (3,4)
    rng = np.random.default_rng(2)

    x = Tensor.randn(3, 4, seed=10)
    c = Tensor.randn(3, 1, seed=11)
    x.requires_grad = True
    c.requires_grad = True

    y = x + c
    grad_out = rng.normal(size=y.shape)

    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out)
    np.testing.assert_allclose(c.grad, grad_out.sum(axis=1, keepdims=True))


def test_exp_backward_matches_numerical_grad():
    # Scalar case to keep it simple: y = exp(x), dy/dx = exp(x)
    x = Tensor(0.3)
    x.requires_grad = True

    y = x.exp()
    y.backward()  # scalar seed => 1

    np.testing.assert_allclose(x.grad, np.exp(0.3), rtol=1e-7, atol=1e-7)


def test_div_backward_no_broadcast_matches_numerical_grad():
    # Scalar check for a/b
    a = Tensor(2.0)
    b = Tensor(4.0)
    a.requires_grad = True
    b.requires_grad = True

    y = a / b
    y.backward()  # scalar

    # d(a/b)/da = 1/b ; d(a/b)/db = -a/b^2
    np.testing.assert_allclose(a.grad, 1.0 / 4.0, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(b.grad, -2.0 / (4.0**2), rtol=1e-7, atol=1e-7)


def test_div_broadcast_denominator_gradient():
    # a: (3,4) / b: (4,) -> (3,4)
    rng = np.random.default_rng(3)

    a = Tensor.randn(3, 4, seed=5)
    b = Tensor.randn(4, seed=6)
    a.requires_grad = True
    b.requires_grad = True

    y = a / b
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    a_np = a.data
    b_np = b.data

    expected_ga = grad_out / b_np  # broadcasts
    expected_gb = (-grad_out * a_np / (b_np**2)).sum(axis=0)

    np.testing.assert_allclose(a.grad, expected_ga, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(b.grad, expected_gb, rtol=1e-6, atol=1e-6)


def test_transpose_backward():
    rng = np.random.default_rng(4)

    x = Tensor.randn(2, 3, seed=7)

    y = x.transpose(1, 0)  # (3,2)
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out.transpose(1, 0))


def test_T_backward_2d():
    rng = np.random.default_rng(5)

    x = Tensor.randn(2, 3, seed=8)
    x.requires_grad = True

    y = x.T
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out.T)


def test_reshape_backward():
    rng = np.random.default_rng(6)

    x = Tensor.randn(2, 3, 4, seed=9)
    x.requires_grad = True

    y = x.reshape(4, 6)
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out.reshape(x.shape))


def test_no_grad_disables_graph_recording():
    x = Tensor(1.0)
    y = Tensor(2.0)

    with no_grad():
        z = x + y

    assert z._autograd_ctx is None
