# test_autograd.py
# Pytest unit tests for autograd-enabled Tensor

import numpy as np

from christorch.tensor import Tensor, no_grad
from christorch.tensor.ops import Add, Exp, Softmax, Truediv


def _op_cls(op):
    """Helper: normalize stored op to a class for robust comparisons."""
    return op if isinstance(op, type) else op.__class__


def _assert_ctx(t: Tensor, op_cls, parents):
    op, ctx = t._autograd_ctx
    assert _op_cls(op) is op_cls
    assert ctx.parents == parents


def test_build_compute_graph():
    x = Tensor(1, requires_grad=True)
    y = Tensor(2, requires_grad=True)
    z = Tensor(3, requires_grad=True)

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


def test_exp_gradient():
    x = Tensor(0.3)
    x.requires_grad = True

    y = x.exp()
    y.backward()

    np.testing.assert_allclose(x.grad, np.exp(0.3), rtol=1e-7, atol=1e-7)


def test_div_backward_no_broadcast_gradient():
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


def test_transpose_gradient():
    rng = np.random.default_rng(4)

    x = Tensor.randn(2, 3, seed=7, requires_grad=True)

    y = x.transpose(1, 0)  # (3,2)
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out.transpose(1, 0))


def test_T_gradient():
    rng = np.random.default_rng(5)

    x = Tensor.randn(2, 3, seed=8)
    x.requires_grad = True

    y = x.T
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out.T)


def test_reshape_gradient():
    rng = np.random.default_rng(6)

    x = Tensor.randn(2, 3, 4, seed=9)
    x.requires_grad = True

    y = x.reshape(4, 6)
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out.reshape(x.shape))


def test_no_grad():
    x = Tensor(1.0)
    y = Tensor(2.0)

    with no_grad():
        z = x + y

    assert z._autograd_ctx is None


def test_sub_gradient_no_broadcast():
    rng = np.random.default_rng(10)

    a = Tensor.randn(3, 4, seed=1)
    a.requires_grad = True
    b = Tensor.randn(3, 4, seed=2)
    b.requires_grad = True

    y = a - b
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(a.grad, grad_out)
    np.testing.assert_allclose(b.grad, -grad_out)


def test_sub_gradient_broadcast_bias():
    # x: (3,4) - b: (4,) -> (3,4)
    rng = np.random.default_rng(11)

    x = Tensor.randn(3, 4, seed=3)
    x.requires_grad = True
    b = Tensor.randn(4, seed=4)
    b.requires_grad = True

    y = x - b
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out)
    np.testing.assert_allclose(b.grad, -grad_out.sum(axis=0))


def test_mul_gradient_no_broadcast():
    rng = np.random.default_rng(12)

    a = Tensor.randn(3, 4, seed=5)
    a.requires_grad = True
    b = Tensor.randn(3, 4, seed=6)
    b.requires_grad = True

    y = a * b
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(a.grad, grad_out * b.data, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(b.grad, grad_out * a.data, rtol=1e-6, atol=1e-6)


def test_mul_gradient_broadcast_bias():
    # x: (3,4) * b: (4,) -> (3,4)
    rng = np.random.default_rng(13)

    x = Tensor.randn(3, 4, seed=7)
    x.requires_grad = True
    b = Tensor.randn(4, seed=8)
    b.requires_grad = True

    y = x * b
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    np.testing.assert_allclose(x.grad, grad_out * b.data, rtol=1e-6, atol=1e-6)
    expected_b = (grad_out * x.data).sum(axis=0)
    np.testing.assert_allclose(b.grad, expected_b, rtol=1e-6, atol=1e-6)


def test_matmul_gradient_2d():
    rng = np.random.default_rng(14)

    A = Tensor.randn(2, 3, seed=9)
    A.requires_grad = True
    B = Tensor.randn(3, 4, seed=10)
    B.requires_grad = True

    Y = A @ B
    grad_out = rng.normal(size=Y.shape)
    Y.backward(grad_out)

    # dL/dA = grad_out @ B^T ; dL/dB = A^T @ grad_out
    expected_A = grad_out @ B.data.T
    expected_B = A.data.T @ grad_out

    np.testing.assert_allclose(A.grad, expected_A, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(B.grad, expected_B, rtol=1e-6, atol=1e-6)


def test_pow_scalar_exponent_gradient():
    # y = x ** c ; dy/dx = c * x**(c-1)
    x = Tensor([1.0, 2.0, 3.0])
    x.requires_grad = True
    c = 3.0

    y = x**c
    grad_out = np.array([0.1, -0.2, 0.3])
    y.backward(grad_out)

    expected = grad_out * c * (x.data ** (c - 1))
    np.testing.assert_allclose(x.grad, expected, rtol=1e-6, atol=1e-6)


def test_sum_all_axes_gradient_scalar_output():
    x = Tensor.randn(2, 3, seed=11)
    x.requires_grad = True
    y = x.sum()  # scalar
    y.backward()

    np.testing.assert_allclose(x.grad, np.ones_like(x.data))


def test_sum_axis_keepdims_false_gradient():
    rng = np.random.default_rng(15)

    x = Tensor.randn(2, 3, seed=12)
    x.requires_grad = True
    y = x.sum(axis=1, keepdims=False)  # shape (2,)
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    expected = np.broadcast_to(grad_out.reshape(2, 1), x.shape)
    np.testing.assert_allclose(x.grad, expected, rtol=1e-6, atol=1e-6)


def test_sum_axis_keepdims_true_gradient():
    rng = np.random.default_rng(16)

    x = Tensor.randn(2, 3, seed=13)
    x.requires_grad = True
    y = x.sum(axis=0, keepdims=True)  # shape (1,3)
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    expected = np.broadcast_to(grad_out, x.shape)
    np.testing.assert_allclose(x.grad, expected, rtol=1e-6, atol=1e-6)


def test_log_gradient():
    # y = log(x) ; dy/dx = 1/x
    rng = np.random.default_rng(17)

    x_np = rng.uniform(0.1, 3.0, size=(3, 4))  # strictly positive
    x = Tensor(x_np)
    x.requires_grad = True

    y = x.log()
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    expected = grad_out * (1.0 / x_np)
    np.testing.assert_allclose(x.grad, expected, rtol=1e-6, atol=1e-6)


def test_relu_gradient():
    rng = np.random.default_rng(18)

    x_np = rng.normal(size=(3, 4))
    x = Tensor(x_np)
    x.requires_grad = True

    y = x.relu()
    grad_out = rng.normal(size=y.shape)
    y.backward(grad_out)

    expected = grad_out * (x_np > 0).astype(x_np.dtype)
    np.testing.assert_allclose(x.grad, expected, rtol=1e-6, atol=1e-6)


def test_relu_at_zero_convention():
    # Most frameworks use grad 0 at x==0 for ReLU; this checks that convention.
    x_np = np.array([-1.0, 0.0, 2.0])
    x = Tensor(x_np)
    x.requires_grad = True

    y = x.relu()
    y.backward(np.array([1.0, 1.0, 1.0]))

    expected = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(x.grad, expected)


def test_softmax_backward_shape_and_finiteness():
    x = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    y = Softmax.apply(x, axis=1)
    y.backward(np.array([[0.1, -0.2, 0.3]]))

    assert x.grad.shape == x.shape
    assert np.isfinite(x.grad).all()


def test_max_backward_propagates_full_shape_gradient():
    x = Tensor([[1.0, 3.0, 2.0], [4.0, 1.0, 0.0]], requires_grad=True)
    y = x.max(axis=1, keepdims=True)  # shape (2, 1)
    y.backward(np.array([[2.0], [3.0]]))

    expected = np.array([[0.0, 2.0, 0.0], [3.0, 0.0, 0.0]])
    np.testing.assert_allclose(x.grad, expected)
