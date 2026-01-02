import matplotlib.pyplot as plt
import numpy as np

from nn.modules.activations import ReLU
from nn.modules.container import Sequential
from nn.modules.linear import Linear
from nn.modules.losses import MSELoss
from tensor import Tensor

if __name__ == '__main__':
    # Reproducibility
    np.random.seed(0)

    # Small dataset
    X_np = np.random.uniform(-1, 1, size=(20, 2))
    y_np = (X_np[:, 0] ** 2 + X_np[:, 1]).reshape(-1, 1)

    # Convert to your Tensor class
    X = Tensor(X_np)
    y = Tensor(y_np)

    model = Sequential(Linear(2, 16), ReLU(), Linear(16, 1))

    criterion = MSELoss()

    lr = 0.05
    epochs = 500

    losses = []

    for epoch in range(epochs):
        # Forward
        preds = model(X)
        loss = criterion(preds, y)

        # Backward
        model.zero_grad()
        loss.backward()

        # Manual SGD step
        for param in model.parameters():
            param.data -= lr * param.grad

        if epoch % 100 == 0:
            print(f'Epoch {epoch}, Loss: {loss.data}')
        losses.append(loss.data)

    plt.plot(losses)
    plt.show()
