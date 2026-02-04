from ..module import Module


class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()
        for i, m in enumerate(modules):
            setattr(self, str(i), m)

    def __setattr__(self, key, value):
        if hasattr(self, '_modules') and not key.isdigit() and isinstance(value, Module):
            raise AttributeError(f'Sequential only accepts numeric keys - got {key}')
        super().__setattr__(key, value)

    def __getitem__(self, idx):
        return list(self._modules.values())[idx]

    def forward(self, x):
        for m in self._modules.values():
            x = m(x)
        return x
