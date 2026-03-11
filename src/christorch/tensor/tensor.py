from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Tuple, Type, Union

import numpy as np

from ..utils.utils import _normalize_axis
from .context_recording_grad import is_recording_grad
from .ops.binary_ops import Pow
from .ops.reduction_ops import Max

if TYPE_CHECKING:
    from ..utils.utils import ArrayLike

from .op import OP, AutogradContext
from .ops import Add, Exp, GetItem, Log, Matmul, Mul, ReLu, Reshape, Sub, Sum, Transpose, Truediv

# TODO: clean up imports


def _to_numpy(x: ArrayLike, *, dtype: Optional[np.dtype] = None) -> np.ndarray:
    """Convert supported inputs to a numpy array."""
    if isinstance(x, Tensor):
        arr = x.data
    else:
        arr = np.asarray(x)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


@dataclass(eq=False)
class Tensor:
    """
    Minimal Tensor wrapper around numpy.ndarray.
    """

    data: np.ndarray
    requires_grad: bool
    _autograd_ctx: Tuple[Type['OP'], AutogradContext] = None
    grad: np.ndarray = None
    _retain_grad = False

    def __init__(self, data: ArrayLike, *, dtype: Optional[np.dtype] = None, copy: bool = False, requires_grad=False):
        arr = _to_numpy(data, dtype=dtype)
        self.data = arr.copy() if copy else arr
        self.requires_grad = requires_grad

    def _assert_can_inplace(self):
        """Raise if an in-place update would invalidate autograd semantics."""
        # 1) Never mutate tensors that have history (non-leaf).
        if self._autograd_ctx is not None:
            raise RuntimeError(
                'In-place op not allowed on a non-leaf tensor (it has autograd history). '
                'Use an out-of-place op instead.'
            )

        # 2) While recording grad, forbid in-place mutation of leaf requires_grad tensors.
        if is_recording_grad() and self.requires_grad:
            raise RuntimeError(
                'In-place op not allowed while recording gradients on a requires_grad tensor. '
                'Wrap the mutation in no_grad() (e.g. optimizer step) or use out-of-place ops.'
            )

    def _inplace_from_kernel(self, OP_cls: Type[OP], *args, **kwargs):
        """Apply an op kernel and write the result into this tensor's existing buffer."""
        arg_datas = [a.data if isinstance(a, Tensor) else a for a in args]
        new_data = OP_cls.kernel(self.data, *arg_datas, **kwargs)

        # enforce true in-place semantics (same shape)
        if new_data.shape != self.data.shape:
            raise ValueError(f'in-place op would change shape {self.data.shape} -> {new_data.shape}')

        # TODO: this makes the operation truly inplace on the numpy level as well - since kernel methods are out of place, we copy the values in the existing buffer here - not optimal for performance but nice since kernel method can be reused. To make it more efficient, I would have to use a numpy-inplace method, which would require a seperate kernel method defeating the purpose of the kernel method alltogether.
        self.data[...] = new_data
        return self

    # TODO: optimise - profiler shows a significant amount of time is being spent in to_numpy called from here!
    def backward(self, grad_in: np.ndarray = None):
        """
        Backpropagate gradients from this tensor to all reachable parents.

        For scalar tensors, ``grad_in`` defaults to 1. For non-scalar tensors, an
        explicit seed gradient is required.
        """
        if grad_in is None:
            if self.ndim == 0:
                grad_in = _to_numpy(1.0)
            else:
                raise ValueError('grad_in must be provided to compute grad for vector valued functions')
        else:
            grad_in = _to_numpy(grad_in)

        # TODO: change this to if self is a Parameter instead of _autograd_ctx is None
        if self.requires_grad and (self._autograd_ctx is None or self._retain_grad):
            self.grad = grad_in if self.grad is None else self.grad + grad_in

        if self._autograd_ctx is not None:
            op_cls = self._autograd_ctx[0]

            ctx = self._autograd_ctx[1]

            grads_out = op_cls.backward(ctx, grad_in)

            for parent, grad_out in zip(ctx.parents, grads_out, strict=True):
                if parent.requires_grad:
                    parent.backward(grad_out)

    def zero_grad(self, set_to_none=True):
        """Clear this tensor's gradient buffer."""
        if set_to_none:
            self.grad = None
        else:
            self.grad = np.zeros_like(self.data)

    def retain_grad(self):
        """Retain gradients for non-leaf tensors during backward."""
        self._retain_grad = True

    def detach(self):
        """Return a view-sharing tensor detached from autograd tracking."""
        out = Tensor.__new__(Tensor)  # bypass __init__ to avoid accidentally setting non-leaf flags
        out.data = self.data  # shared storage
        out.requires_grad = False
        out.grad = None
        out._autograd_ctx = None
        return out

    # in place version
    def detach_(self):
        """Detach this tensor from autograd tracking in-place."""
        self.requires_grad = False
        self._autograd_ctx = None
        self.grad = None
        return self

    # ---- basic properties ----
    @property
    def shape(self) -> Tuple[int, ...]:
        """Tuple of tensor dimensions."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return self.data.ndim

    @property
    def dtype(self) -> np.dtype:
        """Element dtype of the underlying array."""
        return self.data.dtype

    @property
    def size(self) -> int:
        """Total number of elements."""
        return self.data.size

    def numpy(self) -> np.ndarray:
        """Return the underlying numpy array (no copy)."""
        return self.data

    def copy(self, requires_grad: bool | None = None) -> 'Tensor':
        """Return a data copy, optionally overriding ``requires_grad``."""
        return Tensor(self.data.copy(), requires_grad=self.requires_grad if requires_grad is None else requires_grad)

    # ---- representation ----
    def __repr__(self) -> str:
        return f'Tensor(shape={self.shape}, dtype={self.dtype}, data={self.data}, grad={self.grad}, requires_grad={self.requires_grad})'

    # ---- indexing ----
    def __getitem__(self, idx: Any) -> 'Tensor':
        return GetItem.apply(self, idx=idx)

    def __setitem__(self, idx: Any, value: ArrayLike) -> None:
        self.data[idx] = _to_numpy(value)

    # ---- fix ----#
    # following code is a fix such that np.array @ Tensor -> Tensor (other ops as well)
    # array priority makes python use Tensor.rmatmul instead of np.array.matmul
    # this is not perfectly reliable, defining __array__ makes it possible for numpy
    # to use its own matmul on a Tensor but this would return a np.array
    __array_priority__ = 1000

    def __array__(self, dtype=None):
        return self.data.astype(dtype, copy=False) if dtype is not None else self.data

    # ---- reshaping / views ----
    # TODO: make passing tuple everywhere consistent!!!
    def reshape(self, *shape: int) -> 'Tensor':
        """Return a reshaped tensor view/copy following Numpy reshape rules."""
        return Reshape.apply(self, shape=shape)

    def transpose(self, *axes: int) -> 'Tensor':
        """Return tensor with permuted axes."""
        return Transpose.apply(self, axes=axes)

    def unsqueeze(self, dim):
        """Insert a size-1 dimension at ``dim``."""
        shape = list(self.shape)

        if dim < 0:
            dim += len(shape) + 1

        shape.insert(dim, 1)
        return self.reshape(*shape)

    def squeeze(self, dim=None):
        """Remove dimensions of size 1, optionally only at ``dim``."""
        shape = list(self.shape)

        if dim is None:
            shape = [d for d in shape if d != 1]
        else:
            if shape[dim] != 1:
                return self
            del shape[dim]

        return self.reshape(*shape)

    def flatten(self, start_dim=1, end_dim=-1):
        shape = self.shape
        ndim = len(shape)

        if end_dim < 0:
            end_dim += ndim
        if start_dim < 0:
            start_dim += ndim

        if not (0 <= start_dim < ndim and 0 <= end_dim < ndim):
            raise IndexError('Dimension out of range')
        if start_dim > end_dim:
            raise ValueError('start_dim must be <= end_dim')

        flattened_dim = 1
        for i in range(start_dim, end_dim + 1):
            flattened_dim *= shape[i]

        new_shape = tuple(shape[:start_dim]) + (flattened_dim,) + tuple(shape[end_dim + 1 :])

        return self.reshape(*new_shape)

    @property
    def T(self) -> 'Tensor':
        """Convenience transpose that reverses all axes."""
        # reverse all axes (matches numpy convention)
        axes = tuple(reversed(range(self.data.ndim)))
        return self.transpose(*axes)

    # ---- reductions ----
    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> 'Tensor':
        """Sum tensor elements over ``axis``."""
        return Sum.apply(self, axis=axis, keepdims=keepdims)

    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> 'Tensor':
        """Compute mean by dividing ``sum`` by the reduced element count."""
        # compute sum over axis
        s = Sum.apply(self, axis=axis, keepdims=keepdims)

        # count how many entries are reduced
        if axis is None:
            n = self.data.size
        else:
            axis_tuple = _normalize_axis(axis, self.data.ndim)
            n = 1
            for ax in axis_tuple:
                n *= self.data.shape[ax]

        return s / n

    def max(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> 'Tensor':
        """Compute maximum over ``axis``."""
        return Max.apply(self, axis=axis, keepdims=keepdims)

    # ---- elementwise ops ----
    def __add__(self, other: ArrayLike) -> 'Tensor':
        return Add.apply(self, other)

    def add_(self, other: ArrayLike, alpha: float = 1.0) -> 'Tensor':
        """In-place addition ``self += alpha * other``."""
        return self._inplace_from_kernel(Add, other, alpha=alpha)

    def __iadd__(self, other: ArrayLike) -> 'Tensor':
        return self.add_(other)

    def __radd__(self, other: ArrayLike) -> 'Tensor':
        return Add.apply(other, self)

    def __sub__(self, other: ArrayLike) -> 'Tensor':
        return Sub.apply(self, other)

    def sub_(self, other: ArrayLike, alpha: float = 1.0) -> 'Tensor':
        """In-place subtraction ``self -= alpha * other``."""
        return self._inplace_from_kernel(Sub, other, alpha=alpha)

    def __isub__(self, other: ArrayLike) -> 'Tensor':
        return self.sub_(other)

    def __rsub__(self, other: ArrayLike) -> 'Tensor':
        return Sub.apply(other, self)

    def __mul__(self, other: ArrayLike) -> 'Tensor':
        return Mul.apply(self, other)

    def mul_(self, other: ArrayLike) -> 'Tensor':
        """In-place elementwise multiplication."""
        return self._inplace_from_kernel(Mul, other)

    def __imul__(self, other: ArrayLike) -> 'Tensor':
        return self.mul_(other)

    def __rmul__(self, other: ArrayLike) -> 'Tensor':
        return Mul.apply(other, self)

    def __truediv__(self, other: ArrayLike) -> 'Tensor':
        return Truediv.apply(self, other)

    def truediv_(self, other: ArrayLike) -> 'Tensor':
        """In-place elementwise true division."""
        return self._inplace_from_kernel(Truediv, other)

    def __itruediv__(self, other: ArrayLike) -> 'Tensor':
        return self.truediv_(other)

    def __rtruediv__(self, other: ArrayLike) -> 'Tensor':
        return Truediv.apply(other, self)

    def __neg__(self) -> 'Tensor':
        return Mul.apply(self, -1)

    def neg_(self) -> Tensor:
        """In-place negation."""
        return self._inplace_from_kernel(Mul, -1)

    def __pow__(self, exponent):
        return Pow.apply(self, exponent=exponent)

    def pow_(self, exponent) -> 'Tensor':
        """In-place scalar power."""
        return self._inplace_from_kernel(Pow, exponent=exponent)

    def __ipow__(self, exponent):
        return self.pow_(exponent)

    # ---- matrix multiply ----
    def __matmul__(self, other: ArrayLike) -> 'Tensor':
        return Matmul.apply(self, other)

    def matmul_(self, other: ArrayLike) -> 'Tensor':
        """In-place matrix multiplication result assignment."""
        return self._inplace_from_kernel(Matmul, other)

    def __imatmul__(self, other: ArrayLike) -> 'Tensor':
        return self.matmul_(other)

    def __rmatmul__(self, other: ArrayLike) -> 'Tensor':
        return Matmul.apply(other, self)

    # ---- simple ufunc-style methods ----
    def exp(self) -> 'Tensor':
        """Elementwise exponential."""
        return Exp.apply(self)

    def exp_(self) -> 'Tensor':
        """In-place elementwise exponential."""
        return self._inplace_from_kernel(Exp)

    def log(self) -> 'Tensor':
        """Elementwise natural logarithm."""
        return Log.apply(self)

    def log_(self):
        """In-place elementwise natural logarithm."""
        return self._inplace_from_kernel(Log)

    def relu(self) -> 'Tensor':
        """Elementwise ReLU activation."""
        return ReLu.apply(self)

    def relu_(self):
        """In-place elementwise ReLU activation."""
        return self._inplace_from_kernel(ReLu)

    # ---- constructors ----
    @classmethod
    def zeros(cls, *shape: int, dtype: Optional[np.dtype] = None) -> 'Tensor':
        """Create a tensor filled with zeros."""
        return cls(np.zeros(shape, dtype=dtype))

    @classmethod
    def ones(cls, *shape: int, dtype: Optional[np.dtype] = None) -> 'Tensor':
        """Create a tensor filled with ones."""
        return cls(np.ones(shape, dtype=dtype))

    @classmethod
    def randn(
        cls, *shape: int, dtype: Optional[np.dtype] = None, seed: Optional[int] = None, requires_grad=False
    ) -> 'Tensor':
        """Create a tensor from standard normal samples."""
        rng = np.random.default_rng(seed)
        arr = rng.standard_normal(size=shape)
        if dtype is not None:
            arr = arr.astype(dtype)
        return cls(arr, requires_grad=requires_grad)
