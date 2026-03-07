from ...tensor import Tensor
from ..functional import cross_entropy_loss, mae_loss, mse_loss
from ..module import Module


class MSELoss(Module):
    """Mean squared error loss module."""

    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: Tensor, label: Tensor):
        """Compute MSE loss."""
        return mse_loss(pred, label, reduction=self.reduction)


class MAELoss(Module):
    """Mean absolute error loss module."""

    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: Tensor, label: Tensor):
        """Compute MAE loss."""
        return mae_loss(pred, label, reduction=self.reduction)


class CrossEntropyLoss(Module):
    """Cross-entropy loss module for class logits."""

    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: Tensor, label: Tensor):
        """Compute cross-entropy loss."""
        return cross_entropy_loss(pred, label, reduction=self.reduction)
