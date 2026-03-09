import numpy as np

from christorch import Tensor
from christorch.data import ConcatDataset, DataLoader, TensorDataset, random_split


def main():
    # Create feature and target tensors
    x = Tensor(np.random.randn(100, 4))
    y = Tensor((x.data[:, 0] + x.data[:, 1] > 0).astype(np.int64))

    # Build a map-style dataset
    dataset = TensorDataset(x, y)

    # Split into train/validation subsets
    train_ds, val_ds = random_split(dataset, [0.8, 0.2], seed=42)

    # DataLoader with batching + shuffling
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    print(f'train batches: {len(train_loader)}')
    print(f'val batches: {len(val_loader)}')

    xb, yb = next(iter(train_loader))
    print('train batch x shape:', xb.shape)
    print('train batch y shape:', yb.shape)

    # Merge datasets with ConcatDataset
    merged = ConcatDataset([train_ds, val_ds])
    merged_loader = DataLoader(merged, batch_size=32, shuffle=False)
    print(f'merged batches: {len(merged_loader)}')


if __name__ == '__main__':
    main()
