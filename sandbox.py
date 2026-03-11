import pickle
from time import perf_counter
from typing import Tuple

import idx2numpy

from christorch import Tensor
from christorch.data import DataLoader, TensorDataset
from christorch.nn import CrossEntropyLoss, Flatten, Linear, Module, ReLU, Sequential
from christorch.optim import SGD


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
    base_path = 'examples/data/'

    tr_images = Tensor(idx2numpy.convert_from_file(base_path + 'train-images.idx3-ubyte').copy()) / 255.0
    tr_labels = Tensor(idx2numpy.convert_from_file(base_path + 'train-labels.idx1-ubyte').copy())
    val_images = Tensor(idx2numpy.convert_from_file(base_path + 't10k-images.idx3-ubyte').copy()) / 255.0
    val_labels = Tensor(idx2numpy.convert_from_file(base_path + 't10k-labels.idx1-ubyte').copy())

    tr_ds = TensorDataset(tr_images, tr_labels)
    val_ds = TensorDataset(val_images, val_labels)

    tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    epochs = 100
    criterion = CrossEntropyLoss()
    model = MLP((784, 256, 128, 10))

    optimizer = SGD(
        model.parameters(),
        lr=0.05,
        momentum=0.9,
        dampening=0.0,
        weight_decay=1e-4,
        nesterov=True,
    )

    losses = []
    epoch_times = []
    batch_times = []

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_times.append(0)
        for x, y_labels in tr_loader:
            bt_start = perf_counter()
            optimizer.zero_grad()
            y_preds = model(x)
            loss = criterion(y_preds, y_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.data)
            td = perf_counter() - bt_start
            batch_times.append(td)
            epoch_times[-1] += td

        epoch_loss /= len(tr_loader)
        losses.append(epoch_loss)
        if epoch % 5 == 0:
            print(f'epoch {epoch} loss: \t {epoch_loss}')

    state = model.state_dict()

    with open('examples/weights/full_prf_weights.pkl', 'wb') as f:
        pickle.dump(state, f)

    metrics = {'losses': losses, 'batch_times': batch_times, 'epoch_times': epoch_times}

    with open('profiling/prf_manual_metrics.pkl', 'wb') as f:
        pickle.dump(metrics, f)
