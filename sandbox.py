import numpy as np

from nn.modules.losses import CrossEntropyLoss
from tensor import Tensor


def lololol():
    logits = Tensor([[2.0, 1.0, 0.1]], requires_grad=True)
    target = np.array([0])

    loss = CrossEntropyLoss()(logits, target)

    z = logits.data - logits.data.max(axis=1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    expected = -log_probs[0, 0]

    np.testing.assert_allclose(loss.data, expected)

    loss.backward()
    assert logits.grad.shape == logits.data.shape
    assert np.isfinite(logits.grad).all()


def make_errror():
    x = Tensor([[1.0, 0.36787944117144233, 0.14956861922263506]], requires_grad=True)  # shape (1,3)
    y = x.sum(axis=1, keepdims=True)
    z = y.sum()
    z.backward()


if __name__ == '__main__':
    lololol()
