Tensor API
==========

The tensor API is modeled closely after PyTorch where possible.
Core concepts include ``Tensor`` operations, autograd-enabled ``OP`` primitives,
and the ``no_grad`` context for gradient-recording control.

Overview
--------

The ``christorch.tensor`` package provides:

- ``Tensor``: ndarray wrapper with operator overloading.
- Autograd graph tracking for differentiable operations.
- Backpropagation through ``Tensor.backward``.
- ``no_grad`` context manager for disabling graph recording.

Autograd
--------

.. automodule:: christorch.tensor.op
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: christorch.tensor.context_recording_grad
   :members:
   :undoc-members:
   :exclude-members: no_grad
   :show-inheritance:

no_grad
-------

.. autofunction:: christorch.tensor.context_recording_grad.no_grad

.. code-block:: python

   from christorch.tensor import Tensor, no_grad

   w = Tensor([1.0, 2.0], requires_grad=True)
   x = Tensor([3.0, 4.0], requires_grad=True)

   y = (w * x).sum()
   y.backward()

   with no_grad():
       w.add_(w.grad, alpha=-0.1)

   w.zero_grad()

Tensor Module
-------------

.. automodule:: christorch.tensor.tensor
   :members:
   :undoc-members:
   :show-inheritance:

Operations
----------

Binary Ops
~~~~~~~~~~

.. automodule:: christorch.tensor.ops.binary_ops
   :members:
   :undoc-members:

Unary Ops
~~~~~~~~~

.. automodule:: christorch.tensor.ops.unary_ops
   :members:
   :undoc-members:

Reduction Ops
~~~~~~~~~~~~~

.. automodule:: christorch.tensor.ops.reduction_ops
   :members:
   :undoc-members:

Reshaping Ops
~~~~~~~~~~~~~

.. automodule:: christorch.tensor.ops.reshaping_ops
   :members:
   :undoc-members:
