from abc import abstractmethod
from typing import Any, Dict, Iterable, List, Union

from ..nn.parameter import Parameter


class Optimizer:
    """Base optimizer with PyTorch-style parameter groups and state dictionaries."""

    def __init__(self, parameters: Union[Iterable[Parameter], List[Dict[str, Any]]], defaults: dict[str, Any]):
        self.defaults = defaults
        self.state: Dict[Any, Dict[str, Any]] = {}  # param -> state dict
        self.param_groups: List[Dict[str, Any]] = []

        if isinstance(parameters, list) and len(parameters) > 0 and isinstance(parameters[0], dict):
            param_groups = parameters  # parameters have been passed group-wise as a collection of dicts
        else:
            param_groups = [{'params': parameters}]  # parameters have been passed raw w.o. custom hyperparams

        for param_group in param_groups:
            self.add_param_group(param_group)

    def add_param_group(self, group: Dict[str, Any]):
        """
        Register a new parameter group and initialize state entries.

        The group must contain ``'params'`` and may override default hyperparameters.
        """
        if 'params' not in group:
            raise ValueError('Parameter Group dict has to hold key "params"')

        group = dict(group)  # shallow copy of group to protect againt external mutations

        for hyperparam, value in self.defaults.items():
            group.setdefault(hyperparam, value)

        params = group['params']

        if not hasattr(params, '__iter__'):
            raise TypeError('"params" must be an iterable of parameters')

        param_list: List[Parameter] = list(params)

        if len(param_list) == 0:
            raise ValueError('param group has no parameters')

        group['params'] = param_list

        for param in group['params']:
            self.state.setdefault(param, {})

        self.validate_hyperparams(**group)
        self.param_groups.append(group)

    @abstractmethod
    def validate_hyperparams(self, **kwargs) -> None:
        """
        Raises a Value error if hyperparameters are invalid for given optimizer.
        :param kwargs:
        :return: None
        """
        return None

    def zero_grad(self, set_to_none=True):
        """Reset gradients for all parameters in all groups."""
        for group in self.param_groups:
            for param in group['params']:
                param.zero_grad(set_to_none=set_to_none)

    @abstractmethod
    def step(self):
        """Perform one optimization step."""
        raise NotImplementedError

    def __repr__(self) -> str:
        name = self.__class__.__name__
        return f'{name}(param_groups={len(self.param_groups)})'

    def get_hparam(self, group: Dict[str, Any], key: str) -> Any:
        """
        Convenience helper: read hyperparameters with a clear error if missing.
        """
        if key not in group:
            raise KeyError(f'missing hyperparameter "{key}" in param group')
        return group[key]
