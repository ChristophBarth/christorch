from christorch.tensor import Tensor

from ..functional import mae_loss, mse_loss
from ..functional.losses import cross_entropy_loss
from ..module import Module


class MSELoss(Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: Tensor, label: Tensor):
        return mse_loss(pred, label, reduction=self.reduction)


class MAELoss(Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: Tensor, label: Tensor):
        return mae_loss(pred, label, reduction=self.reduction)


class CrossEntropyLoss(Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: Tensor, label: Tensor):
        return cross_entropy_loss(pred, label, reduction=self.reduction)
