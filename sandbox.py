from nn.parameter import Parameter

if __name__ == '__main__':
    x = Parameter.randn(5, 4)
    print(type(x))
