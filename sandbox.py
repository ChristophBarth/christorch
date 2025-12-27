import numpy as np

from tensor import Tensor

if __name__ == '__main__':
    A = np.array([[1, 2], [3, 4]])
    t = Tensor([[5, 6], [7, 8]])
    out = A @ t
    print(out)
