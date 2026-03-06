Tensor Basics
=============

This example demonstrates tensor creation, arithmetic, reductions, and matrix multiplication.

.. code-block:: python

   from christorch.tensor import Tensor

   x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
   y = Tensor([[0.5, -1.0], [1.5, 2.0]], requires_grad=True)

   z = x * y + 2.0
   s = z.sum()
   s.backward()

   print(s.data)      # scalar value
   print(x.grad)      # gradient wrt x
   print(y.grad)      # gradient wrt y
