from christorch.tensor import Tensor
from christorch.tensor.ops import Abs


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


def cross_entropy_loss(pred: Tensor, label: Tensor, reduction='mean'):
    """

    :param pred: raw logits in - shape (batch_size, num_classes)
    :param label: class indices - shape (batch_size,)
    :return: scalar Tensor holding cross entropy loss
    """

    # Shapes
    B, C = pred.shape

    # logsumexp over classes (stable):
    # logsumexp(z) = m + log(sum(exp(z - m)))
    m = pred.max(axis=1, keepdims=True)  # (B, 1)
    z = pred - m  # (B, C)
    lse = m.squeeze(1) + (z.exp().sum(axis=1)).log()  # (B,)

    # Pick the logits of the true classes
    true_logits = pred[range(B), label]  # (B,)

    # CE = -log softmax = logsumexp - true_logit
    losses = lse - true_logits  # (B,)

    if reduction == 'none':
        return losses
    if reduction == 'sum':
        return losses.sum()
    if reduction == 'mean':
        return losses.mean()
    raise ValueError(f'Invalid reduction: {reduction}')
