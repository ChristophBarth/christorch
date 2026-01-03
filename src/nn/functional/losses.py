from tensor import Tensor
from tensor.ops import Abs


def mse_loss(pred: Tensor, label: Tensor, reduction: str = 'mean') -> Tensor:
    sq_diff = (pred - label) ** 2
    if reduction == 'mean':
        return sq_diff.mean()
    elif reduction == 'sum':
        return sq_diff.sum()
    else:
        raise ValueError(f'reduction mode {reduction} unknown - must be mean or sum')


def mae_loss(pred: Tensor, label: Tensor, reduction='mean'):
    abs_diff = Abs.apply(pred - label)
    if reduction == 'mean':
        return abs_diff.mean()
    elif reduction == 'sum':
        return abs_diff.sum()
    else:
        raise ValueError(f'reduction mode {reduction} unknown - must be mean or sum')


# TODO: cross entropy loss
# TODO: mae
# TODO: nll
