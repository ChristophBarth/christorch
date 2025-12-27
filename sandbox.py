from src.tensor.tensor import Tensor

if __name__ == "__main__":

    x = Tensor([1,2,3]).reshape(3,1)
    y = Tensor([4,5,6]).reshape(3,1)

    z = x + y

    print(f"{x} + {y} = {z}")

    outer = x @ y.T
    print(outer)