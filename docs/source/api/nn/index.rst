NN API
======

The ``nn`` API mirrors PyTorch's module-first style: define ``Module`` graphs,
register ``Parameter`` instances automatically, and compose layers via ``Sequential``.

Overview
--------

The ``christorch.nn`` package includes:

- ``Module`` and ``Parameter`` abstractions.
- Basic layers (``Linear``, ``LayerNorm``).
- Activation and loss modules.
- Container module (``Sequential``).

``Module`` auto-registers submodules and parameters via ``__setattr__``,
enabling recursive traversal for optimization and checkpointing.

API
---

.. automodule:: christorch.nn.module
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: christorch.nn.parameter
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: christorch.nn.modules
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: christorch.nn.functional
   :members:
   :undoc-members:
   :show-inheritance:
