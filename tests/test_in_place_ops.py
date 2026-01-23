import numpy as np

from christorch.tensor import Tensor


def test_add_inplace_matches_numpy_and_returns_self():
    x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
    y = Tensor(np.array([[10.0, 20.0], [30.0, 40.0]]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    out = x.add_(y)

    assert out is x
    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0 + y.data)


def test_iadd_inplace_operator():
    x = Tensor(np.array([1.0, 2.0, 3.0]))
    y = Tensor(np.array([4.0, 5.0, 6.0]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    x += y

    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0 + y.data)


def test_sub_inplace_matches_numpy_and_returns_self():
    x = Tensor(np.array([[5.0, 6.0], [7.0, 8.0]]))
    y = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    out = x.sub_(y)

    assert out is x
    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0 - y.data)


def test_isub_inplace_operator():
    x = Tensor(np.array([10.0, 20.0, 30.0]))
    y = Tensor(np.array([1.0, 2.0, 3.0]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    x -= y

    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0 - y.data)


def test_mul_inplace_matches_numpy_and_returns_self():
    x = Tensor(np.array([[1.5, 2.0], [3.0, 4.5]]))
    y = Tensor(np.array([[2.0, 3.0], [4.0, 5.0]]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    out = x.mul_(y)

    assert out is x
    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0 * y.data)


def test_imul_inplace_operator():
    x = Tensor(np.array([2.0, 3.0, 4.0]))
    y = Tensor(np.array([10.0, 0.5, -2.0]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    x *= y

    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0 * y.data)


def test_truediv_inplace_matches_numpy_and_returns_self():
    x = Tensor(np.array([[8.0, 9.0], [10.0, 12.0]]))
    y = Tensor(np.array([[2.0, 3.0], [5.0, 4.0]]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    out = x.truediv_(y)

    assert out is x
    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0 / y.data)


def test_itruediv_inplace_operator():
    x = Tensor(np.array([10.0, 20.0, 30.0]))
    y = Tensor(np.array([2.0, 4.0, 5.0]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    x /= y

    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0 / y.data)


def test_neg_inplace_matches_numpy_and_returns_self():
    x = Tensor(np.array([[-1.0, 2.0], [-3.0, 4.0]]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    out = x.neg_()

    assert out is x
    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, -x0)


def test_pow_inplace_matches_numpy_and_returns_self_scalar_exp():
    x = Tensor(np.array([[2.0, 3.0], [4.0, 5.0]]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    out = x.pow_(2)

    assert out is x
    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0**2)


def test_ipow_inplace_operator_scalar_exp():
    x = Tensor(np.array([2.0, 3.0, 4.0]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    x **= 3

    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, x0**3)


def test_matmul_inplace_matches_numpy_and_returns_self_square():
    a = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
    b = Tensor(np.array([[2.0, 0.0], [1.0, 2.0]]))

    a0 = a.data.copy()
    data_id0 = id(a.data)

    out = a.matmul_(b)

    assert out is a
    assert id(a.data) == data_id0
    np.testing.assert_allclose(a, a0 @ b.data)


def test_imatmul_inplace_operator_square():
    a = Tensor(np.array([[1.0, -1.0], [2.0, 0.5]]))
    b = Tensor(np.array([[3.0, 1.0], [4.0, 2.0]]))

    a0 = a.data.copy()
    data_id0 = id(a.data)

    a @= b

    assert id(a.data) == data_id0
    np.testing.assert_allclose(a, a0 @ b.data)


def test_exp_inplace_matches_numpy_and_returns_self():
    x = Tensor(np.array([[-1.0, 0.0], [1.0, 2.0]]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    out = x.exp_()

    assert out is x
    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, np.exp(x0))


def test_log_inplace_matches_numpy_and_returns_self():
    x = Tensor(np.array([[1.0, np.e], [10.0, 0.5]]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    out = x.log_()

    assert out is x
    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, np.log(x0))


def test_relu_inplace_matches_numpy_and_returns_self():
    x = Tensor(np.array([[-2.0, -0.0], [3.0, -4.0]]))

    x0 = x.data.copy()
    data_id0 = id(x.data)

    out = x.relu_()

    assert out is x
    assert id(x.data) == data_id0
    np.testing.assert_allclose(x, np.maximum(x0, 0.0))
