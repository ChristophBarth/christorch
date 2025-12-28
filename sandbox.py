from tensor import Tensor

if __name__ == '__main__':
    A = Tensor([[1, 2], [3, 4]])
    B = Tensor([[5, 6], [7, 8]])
    out = A + B
    print(out)
