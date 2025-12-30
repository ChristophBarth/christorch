import numpy as np

from tensor import Tensor

if __name__ == '__main__':
    x = Tensor(np.array([-2, 2]))
    y = x**2
    grad_dir = np.ones(y.shape)
    y.backward(grad_dir)
    print(x.grad)
