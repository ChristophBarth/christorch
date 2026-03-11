from ...tensor import Tensor


def reshape(x: Tensor, shape: tuple[int, ...]) -> Tensor:
    return x.reshape(*shape)


def flatten(x: Tensor, start_dim: int = 1, end_dim: int = -1) -> Tensor:
    return x.flatten(start_dim=start_dim, end_dim=end_dim)
