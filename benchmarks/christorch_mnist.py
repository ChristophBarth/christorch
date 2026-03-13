from typing import Tuple

import idx2numpy
from torch import Tensor
from torch.nn import CrossEntropyLoss, Flatten, Linear, Module, ReLU, Sequential
from torch.optim import SGD
from torch.utils.data import DataLoader, TensorDataset, random_split


class MLP(Module):
    def __init__(self, shapes: Tuple[int, ...], output_activation=None):
        super().__init__()

        layers = [Flatten()]
        for in_dim, out_dim in zip(shapes[:-1], shapes[1:], strict=False):
            layers.append(Linear(in_dim, out_dim))
            layers.append(ReLU())

        layers = layers[:-1]  # remove final activation
        if output_activation:
            layers.append(output_activation)

        self.net = Sequential(*layers)

    def forward(self, x):
        return self.net(x)


if __name__ == '__main__':
    base_path = '../examples/data/'

    images = Tensor(idx2numpy.convert_from_file(base_path + 'train-images.idx3-ubyte').copy()) / 255.0
    labels = Tensor(idx2numpy.convert_from_file(base_path + 'train-labels.idx1-ubyte').copy()).long()
    val_images = Tensor(idx2numpy.convert_from_file(base_path + 't10k-images.idx3-ubyte').copy()) / 255.0
    val_labels = Tensor(idx2numpy.convert_from_file(base_path + 't10k-labels.idx1-ubyte').copy()).long()

    ds = TensorDataset(images, labels)
    tr_ds, val_ds = random_split(ds, [1.0, 0.0])  # trivial training split - no validation needed here
    test_ds = TensorDataset(val_images, val_labels)

    tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    epochs = 100
    criterion = CrossEntropyLoss()
    model = MLP((784, 256, 128, 10))

    optimizer = SGD(
        model.parameters(),
        lr=0.001,
        momentum=0.9,
        dampening=0.0,
        weight_decay=1e-4,
        nesterov=True,
    )

    losses = []

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for x, y_labels in tr_loader:
            optimizer.zero_grad()
            y_preds = model(x)
            loss = criterion(y_preds, y_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.data)

        epoch_loss /= len(tr_loader)
        losses.append(epoch_loss)
        if epoch % 5 == 0:
            print(f'epoch {epoch} loss: \t {epoch_loss:.3f}')
