Examples and Demonstrations
===========================

This section demonstrates practical Christorch workflows, from basic derivatives
to training small neural networks. Each notebook is intended to be run top-to-bottom
and focuses on one core idea, so you can build intuition incrementally.

Autograd Walkthrough
--------------------

The autograd walkthrough introduces how computation graphs are built and how gradients
flow backward through tensor operations. It is the best starting point if you want to
understand the framework internals before training full models.

Notebook: :download:`examples/autograd_walkthrough.ipynb <../../../examples/autograd_walkthrough.ipynb>`

1D Derivative
-------------

This notebook focuses on a simple one-dimensional function to show derivative estimation
and exact gradient computation in a controlled setting. It is useful for sanity-checking
your understanding of backward passes and gradient signs.

Notebook: :download:`examples/1d_derivative.ipynb <../../../examples/1d_derivative.ipynb>`

MLP
---

The MLP example demonstrates a complete training loop with modules, losses, and an optimizer.
It shows how Christorch components fit together in a standard supervised learning setup.

Notebook: :download:`examples/mlp.ipynb <../../../examples/mlp.ipynb>`

MNIST
-----

The MNIST notebook scales the same ideas to a real image classification task. It provides
an end-to-end reference for dataset handling, model training, and evaluation on a familiar benchmark.

Notebook: :download:`examples/mnist.ipynb <../../../examples/mnist.ipynb>`
