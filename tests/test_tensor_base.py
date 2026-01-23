# Pytest unit tests for Tensor class (no autodiff).

import numpy as np
import pytest

from christorch.tensor import Tensor


def test_init_from_list_and_properties():
    t = Tensor([1, 2, 3])
    assert isinstance(t.data, np.ndarray)
    assert t.shape == (3,)
    assert t.ndim == 1
    assert t.size == 3
    assert t.dtype == np.asarray([1, 2, 3]).dtype


def test_init_from_numpy_no_copy_by_default():
    arr = np.array([1.0, 2.0, 3.0])
    t = Tensor(arr)  # default copy=False
    arr[0] = 99.0
    assert t.data[0] == 99.0  # shares memory


def test_init_copy_true_detaches_from_source():
    arr = np.array([1.0, 2.0, 3.0])
    t = Tensor(arr, copy=True)
    arr[0] = 99.0
    assert t.data[0] == 1.0  # independent copy


def test_init_dtype_casting():
    t = Tensor([1, 2, 3], dtype=np.float32)
    assert t.dtype == np.float32
    assert t.data.dtype == np.float32


def test_numpy_returns_underlying_array():
    t = Tensor([1, 2, 3])
    arr = t.numpy()
    assert arr is t.data


def test_copy_returns_independent_tensor():
    t1 = Tensor([1, 2, 3])
    t2 = t1.copy()
    assert isinstance(t2, Tensor)
    assert np.array_equal(t1.data, t2.data)
    t2.data[0] = 999
    assert t1.data[0] != t2.data[0]


def test_getitem_returns_tensor():
    t = Tensor([[1, 2], [3, 4]])
    s = t[0]
    assert isinstance(s, Tensor)
    assert np.array_equal(s.data, np.array([1, 2]))


def test_setitem_accepts_scalar_and_tensor():
    t = Tensor([1, 2, 3])
    t[0] = 10
    assert np.array_equal(t.data, np.array([10, 2, 3]))

    t[1] = Tensor(77)
    assert np.array_equal(t.data, np.array([10, 77, 3]))


def test_reshape():
    t = Tensor([1, 2, 3, 4, 5, 6])
    r = t.reshape((2, 3))
    assert r.shape == (2, 3)
    assert np.array_equal(r.data, np.array([[1, 2, 3], [4, 5, 6]]))


def test_transpose_and_T_2d():
    t = Tensor([[1, 2, 3], [4, 5, 6]])
    tr = t.transpose(1, 0)
    assert tr.shape == (3, 2)
    assert np.array_equal(tr.data, np.array([[1, 4], [2, 5], [3, 6]]))

    tt = t.T
    assert tt.shape == (3, 2)
    assert np.array_equal(tt.data, np.array([[1, 4], [2, 5], [3, 6]]))


def test_T_1d_is_noop_shape():
    t = Tensor([1, 2, 3])
    tt = t.T
    assert tt.shape == (3,)  # NumPy behavior for 1D


def test_sum_and_mean():
    t = Tensor([[1, 2, 3], [4, 5, 6]])

    s_all = t.sum()
    assert s_all.shape == ()
    assert s_all.data.item() == 21

    s_axis0 = t.sum(axis=0)
    assert s_axis0.shape == (3,)
    assert np.array_equal(s_axis0.data, np.array([5, 7, 9]))

    s_axis1_keep = t.sum(axis=1, keepdims=True)
    assert s_axis1_keep.shape == (2, 1)
    assert np.array_equal(s_axis1_keep.data, np.array([[6], [15]]))

    m_all = t.mean()
    assert m_all.shape == ()
    assert m_all.data.item() == pytest.approx(3.5)

    m_axis0 = t.mean(axis=0)
    assert np.array_equal(m_axis0.data, np.array([2.5, 3.5, 4.5]))


def test_elementwise_add_sub_mul_div_with_scalar():
    t = Tensor([1.0, 2.0, 3.0])

    assert np.array_equal((t + 1).data, np.array([2.0, 3.0, 4.0]))
    assert np.array_equal((1 + t).data, np.array([2.0, 3.0, 4.0]))

    assert np.array_equal((t - 1).data, np.array([0.0, 1.0, 2.0]))
    assert np.array_equal((10 - t).data, np.array([9.0, 8.0, 7.0]))

    assert np.array_equal((t * 2).data, np.array([2.0, 4.0, 6.0]))
    assert np.array_equal((2 * t).data, np.array([2.0, 4.0, 6.0]))

    assert np.array_equal((t / 2).data, np.array([0.5, 1.0, 1.5]))
    assert np.array_equal((12 / t).data, np.array([12.0, 6.0, 4.0]))


def test_elementwise_ops_with_tensor():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])

    assert np.array_equal((a + b).data, np.array([5, 7, 9]))
    assert np.array_equal((a - b).data, np.array([-3, -3, -3]))
    assert np.array_equal((a * b).data, np.array([4, 10, 18]))
    assert np.allclose((b / a).data, np.array([4.0, 2.5, 2.0]))


def test_broadcasting_forward_behavior_matches_numpy():
    x = Tensor(np.ones((3, 4)))
    b = Tensor(np.arange(4))
    out = x + b
    assert out.shape == (3, 4)
    expected = np.ones((3, 4)) + np.arange(4)
    assert np.array_equal(out.data, expected)


def test_neg():
    t = Tensor([1, -2, 3])
    out = -t
    assert np.array_equal(out.data, np.array([-1, 2, -3]))


def test_matmul_vector_vector_is_dot_product():
    x = Tensor([1, 2, 3])
    y = Tensor([4, 5, 6])
    out = x @ y
    assert out.shape == ()
    assert out.data.item() == 32  # 1*4 + 2*5 + 3*6


def test_matmul_matrix_vector():
    A = Tensor([[1, 2, 3], [4, 5, 6]])
    x = Tensor([1, 0, -1])
    out = A @ x
    assert out.shape == (2,)
    assert np.array_equal(out.data, np.array([-2, -2]))


def test_matmul_matrix_matrix():
    A = Tensor([[1, 2], [3, 4]])
    B = Tensor([[5, 6], [7, 8]])
    out = A @ B
    assert out.shape == (2, 2)
    assert np.array_equal(out.data, np.array([[19, 22], [43, 50]]))


def test_matmul_rmatmul_works():
    A = np.array([[1, 2], [3, 4]])
    t = Tensor([[5, 6], [7, 8]])
    out = A @ t
    assert isinstance(out, Tensor)
    assert np.array_equal(out.data, A @ t.data)


def test_exp_log_relu():
    t = Tensor([0.0, 1.0, 2.0])

    t_exp = t.exp()
    assert np.allclose(t_exp.data, np.exp(np.array([0.0, 1.0, 2.0])))

    # avoid log(0)
    t2 = Tensor([1.0, np.e])
    t2_log = t2.log()
    assert np.allclose(t2_log.data, np.log(np.array([1.0, np.e])))

    r = Tensor([-1.0, 0.0, 2.0]).relu()
    assert np.array_equal(r.data, np.array([0.0, 0.0, 2.0]))


def test_constructors_zeros_ones_randn():
    z = Tensor.zeros(2, 3)
    assert z.shape == (2, 3)
    assert np.array_equal(z.data, np.zeros((2, 3)))

    o = Tensor.ones(1, 4, dtype=np.float32)
    assert o.dtype == np.float32
    assert np.array_equal(o.data, np.ones((1, 4), dtype=np.float32))

    r1 = Tensor.randn(2, 2, seed=123)
    r2 = Tensor.randn(2, 2, seed=123)
    assert np.allclose(r1.data, r2.data)  # deterministic with seed


def test_operations_do_not_mutate_inputs():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])

    _ = a + b
    _ = a * 2
    _ = -a

    assert np.array_equal(a.data, np.array([1, 2, 3]))
    assert np.array_equal(b.data, np.array([4, 5, 6]))


def test_reshape_invalid_raises():
    t = Tensor([1, 2, 3, 4, 5, 6])
    with pytest.raises(ValueError):
        _ = t.reshape((4, 4))


def test_pow():
    t = Tensor.randn(2, 3, 4)
    squared = t**2

    np.testing.assert_allclose(squared.data, t.data**2)

    inv_cube = t**-3
    np.testing.assert_allclose(inv_cube.data, t.data**-3)
