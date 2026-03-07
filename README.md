# Christorch

Christorch is a small educational clone of PyTorch built on top of Numpy.
It is designed to keep the core ML workflow close to PyTorch while remaining compact and easy to inspect.

## What It Includes

- `Tensor` API with operator overloading and broadcasting
- Reverse-mode autograd with computation graph tracking
- `no_grad()` context manager for inference and optimizer updates
- `nn.Module` / `nn.Parameter` abstractions
- Common modules: `Linear`, `LayerNorm`, activations, losses, `Sequential`
- `optim.Optimizer` base class and `SGD` (momentum, dampening, weight decay, Nesterov)
- Unit test suite for tensor ops, autograd, modules, and optimizers
- Sphinx documentation and a separate LaTeX project report

## Project Layout

- `src/christorch/` - library source code
- `tests/` - pytest test suite
- `docs/` - Sphinx documentation
- `examples/` - notebooks and usage examples
- `report_latex/` - LaTeX report source

## Installation

Local editable install

```bash
python -m pip install -e .
python -m pip install -e .[dev]
```

## Quick Example

```python
from christorch.tensor import Tensor
from christorch.nn import Linear, MSELoss
from christorch.optim import SGD

x = Tensor([[1.0, 2.0]], requires_grad=True)
target = Tensor([[0.0]], requires_grad=False)

model = Linear(2, 1)
criterion = MSELoss()
optimizer = SGD(model.parameters(), lr=1e-2)

pred = model(x)
loss = criterion(pred, target)
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

## Build Documentation

```bash
cd docs
make html
```

Generated HTML is available at `docs/build/html/index.html`.

## GitLab Pages (Auto-Published Docs)

Documentation is automatically published to GitLab Pages on every push to `main`.
The CI `pages` job builds Sphinx docs and publishes `docs/build/html` as the Pages artifact.

To find the live URL:

- GitLab project -> `Deploy` -> `Pages`

## Run Tests

```bash
pytest -q
```

Coverage reports are produced in CI (`coverage.xml` and `htmlcov/`) and kept as job artifacts.


## Notes on API Design

Christorch intentionally mirrors PyTorch naming and usage patterns where practical,
while keeping the codebase minimal for educational clarity.

## Author

Christoph Barth
