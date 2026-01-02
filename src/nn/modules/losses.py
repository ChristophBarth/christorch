from tensor import Tensor

from ..functional import mse_loss
from ..module import Module


class MSELoss(Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: Tensor, label: Tensor):
        return mse_loss(pred, label, reduction=self.reduction)
