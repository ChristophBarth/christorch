import numpy as np

from christorch import DataLoader, Tensor, TensorDataset, random_split
from christorch.data import ConcatDataset

x = Tensor(np.random.randn(100, 4))
y = Tensor((x.data[:, 0] > 0).astype(np.int64))

dataset = TensorDataset(x, y)
train_ds, val_ds = random_split(dataset, [0.8, 0.2], seed=42)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16)

xb, yb = next(iter(train_loader))
print(xb.shape, yb.shape)

merged = ConcatDataset([train_ds, val_ds])
print(len(DataLoader(merged, batch_size=32)))
