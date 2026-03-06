Optimization API
================

The optimizer API follows PyTorch conventions with parameter groups,
state dictionaries, and ``step``/``zero_grad`` workflows.

Overview
--------

The optimization package currently provides:

- ``Optimizer`` base class with parameter groups and state handling.
- ``SGD`` with momentum, dampening, weight decay, and Nesterov support.

The update logic is executed within ``no_grad()`` to avoid autograd graph pollution.

API
---

.. automodule:: christorch.optim.optimizer
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: christorch.optim.optimizers.sgd
   :members:
   :undoc-members:
   :show-inheritance:
