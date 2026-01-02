from tensor import Tensor


def mse_loss(pred: Tensor, label: Tensor, reduction: str = 'mean') -> Tensor:
    sq_diff = (pred - label) ** 2
    if reduction == 'mean':
        return sq_diff.mean()
    elif reduction == 'sum':
        return sq_diff.sum()
    else:
        raise ValueError(f'reduction mode {reduction} unknown - must be mean or sum')


# TODO: cross entropy loss
# TODO: mae
# TODO: nll
