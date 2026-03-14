Data API
========

The ``data`` API provides the minimal map-style dataset and batching stack
needed for common ML workflows, modeled after ``torch.utils.data``.

Overview
--------

The ``christorch.data`` package includes:

- ``Dataset`` interface for indexable datasets.
- ``TensorDataset``, ``Subset``, and ``ConcatDataset`` helpers.
- ``random_split`` for deterministic train/validation/test partitioning.
- ``Sampler`` abstractions (sequential and random).
- ``DataLoader`` with mini-batching and default collation.

API
---

.. automodule:: christorch.data.dataset
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: christorch.data.sampler
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: christorch.data.dataloader
   :members:
   :undoc-members:
   :show-inheritance:
