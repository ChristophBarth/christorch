from dataclasses import dataclass
from typing import Optional

import numpy as np

from tensor import Tensor
from utils.utils import ArrayLike


@dataclass(init=False)
class Parameter(Tensor):
    """
    A Tensor subclass that marks learnable weights.
    Defaults to requires_grad=True.
    """

    def __init__(
        self, data: ArrayLike, *, dtype: Optional[np.dtype] = None, copy: bool = False, requires_grad: bool = True
    ):
        super().__init__(data, dtype=dtype, copy=copy, requires_grad=requires_grad)

    def __repr__(self):
        return f'Parameter(data={self.data!r}, requires_grad={self.requires_grad})'
