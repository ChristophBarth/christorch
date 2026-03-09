from ...tensor import Tensor
from ..module import Module
from ..parameter import Parameter


class LayerNorm(Module):
    """Layer normalization over the last ``len(normalized_shape)`` dimensions."""

    def __init__(self, normalized_shape, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if elementwise_affine:
            self.gamma = Parameter.ones(*self.normalized_shape)
            self.beta = Parameter.zeros(*self.normalized_shape)
        else:
            self.gamma = None
            self.beta = None

    def forward(self, x: Tensor) -> Tensor:
        """Normalize input and apply optional affine parameters."""
        # normalize over the last len(normalized_shape) axes
        k = len(self.normalized_shape)
        axes = tuple(range(x.ndim - k, x.ndim))

        mean = x.mean(axis=axes, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=axes, keepdims=True)
        x_hat = (x - mean) / (var + self.eps) ** 0.5

        if self.elementwise_affine:
            # gamma/beta broadcast across leading dims automatically
            return self.gamma * x_hat + self.beta
        return x_hat


# TODO: BatchNorm
# TODO: BatchNorm2d
