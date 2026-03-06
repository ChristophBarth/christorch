from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np

from christorch.nn.parameter import Parameter
from christorch.tensor import Tensor


class Module:
    """Base class for neural-network modules with recursive parameter registration."""

    _modules: dict[str, 'Module']
    _parameters: dict[str, Parameter]

    def __init__(self) -> None:
        """
        Create a new Module.

        Notes:
        - ``training`` controls behavior of layers like Dropout/BatchNorm
        - ``_modules`` and ``_parameters`` are populated automatically via ``__setattr__``.
        """
        self.training = True
        self._modules = {}
        self._parameters = {}

    # Attribute interception to register Parameters to _parameters and Modules to _modules.
    def __setattr__(self, key: str, value) -> None:
        """
        Intercept attribute assignment to auto-register submodules and parameters.

        If you do:
            self.linear = Linear(...)
        the assigned module ends up in ``self._modules["linear"]``.

        If you do:
            self.weight = Parameter(...)
        the parameter ends up in ``self._parameters["weight"]``.

        Everything is still set as a normal Python attribute as well.
        """
        if hasattr(self, '_modules') and key in self._modules and not isinstance(value, Module):
            del self._modules[key]
        if hasattr(self, '_parameters') and key in self._parameters and not isinstance(value, Parameter):
            del self._parameters[key]

        # Only register once internal dicts exist (after __init__ begins).
        if hasattr(self, '_modules') and isinstance(value, Module):
            self._modules[key] = value
        elif hasattr(self, '_parameters') and isinstance(value, Parameter):
            self._parameters[key] = value

        # actually set the attribute
        object.__setattr__(self, key, value)

    def __call__(self, *args, **kwargs):
        """
        Make modules callable: ``y = module(x)`` delegates to ``forward``.
        """
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        """
        Compute the module's output.

        Subclasses MUST override this method.
        """
        raise NotImplementedError

    def zero_grad(self, set_to_none=True) -> None:
        """
        Set all parameter gradients in this module (and submodules) to zero.
        """
        for p in self.parameters():
            p.zero_grad(set_to_none=set_to_none)

    def parameters(self) -> Iterator[Parameter]:
        """
        Yield all parameters in this module and all descendant submodules.
        """
        # Parameters owned directly by this module.
        yield from self._parameters.values()

        # Recursively yield parameters from children.
        for submodule in self._modules.values():
            yield from submodule.parameters()

    def named_parameters(self, prefix: str = '') -> Iterator[Tuple[str, Parameter]]:
        """
        Yield ``(name, parameter)`` pairs for this module and submodules.

        Args:
            prefix: Name prefix used during recursion (internal use).
        """
        for name, p in self._parameters.items():
            yield prefix + name, p

        for name, m in self._modules.items():
            yield from m.named_parameters(prefix + name + '.')

    def train(self, mode: bool = True) -> None:
        """
        Set training mode for this module and all submodules.
        """
        self.training = mode
        for submodule in self._modules.values():
            submodule.train(mode=mode)

    def eval(self) -> None:
        """
        Convenience wrapper for ``self.train(False)``.
        """
        self.train(mode=False)

    def state_dict(self) -> dict[str, Tensor]:
        """
        Return a flat mapping from parameter names to their underlying data tensors.

        The keys match ``named_parameters`` (e.g. "layer1.weight").
        """
        return {name: param.data for name, param in self.named_parameters()}

    def load_state_dict(self, state_dict: dict[str, np.ndarray], strict: bool = True, prefix: str = '') -> None:
        """
        Load parameter data from a state dict (recursively).

        Args:
            state_dict: Mapping from parameter name to tensor
            strict: If True, missing keys raise KeyError. If False, missing keys are skipped.
            prefix: Name prefix used during recursion (internal use).

        Raises:
            KeyError: If a key is missing and ``strict=True``.
            ValueError: If a tensor shape doesn't match the target parameter.
        """
        # Load parameters owned by this module.
        for name, param in self._parameters.items():
            key = prefix + name

            if key not in state_dict:
                if strict:
                    raise KeyError(f'Missing key: {key}')
                continue

            value = state_dict[key]
            if param.data.shape != value.shape:
                raise ValueError(f'Shape mismatch for {key}: {param.data.shape} vs {value.shape}')

            # Assign raw data tensor (keeps Parameter wrapper intact).
            param.data = value

        # Recurse into submodules.
        for name, module in self._modules.items():
            module.load_state_dict(state_dict, strict=strict, prefix=prefix + name + '.')
