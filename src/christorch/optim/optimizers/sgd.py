from typing import Any, Iterable, Union

from ...nn.parameter import Parameter
from ...tensor.context_recording_grad import no_grad
from ..optimizer import Optimizer


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum-style variants."""

    ALLOWED_KEYS = {'params', 'lr', 'momentum', 'dampening', 'weight_decay', 'nesterov'}

    def validate_hyperparams(self, **kwargs):
        """Validate SGD hyperparameters and group keys."""
        extra = set(kwargs.keys()) - self.ALLOWED_KEYS
        if extra:
            raise KeyError(f'SGD: unexpected hyperparameters {sorted(extra)}')

        lr = kwargs['lr']
        momentum = kwargs['momentum']
        dampening = kwargs['dampening']
        wd = kwargs['weight_decay']
        nesterov = kwargs['nesterov']

        if lr < 0:
            raise ValueError(f'lr must be >= 0 - got {lr}')
        if momentum < 0:
            raise ValueError(f'momentum must be >= 0 - got {momentum}')
        if dampening < 0:
            raise ValueError(f'dampening must be >= 0 - got {dampening}')
        if wd < 0:
            raise ValueError(f'weight_decay must be >= 0 - got {wd}')
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError('Nesterov requires momentum > 0 and dampening == 0')

    def __init__(
        self,
        params: Union[Iterable[Parameter], dict[str, Any]],
        lr: float = 1e-3,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )

        self.validate_hyperparams(**defaults)
        super().__init__(params, defaults)

    def step(self):
        """Apply one SGD update to all parameters with available gradients."""
        with no_grad():
            for group in self.param_groups:
                lr = group['lr']
                momentum = group['momentum']
                dampening = group['dampening']
                weight_decay = group['weight_decay']
                nesterov = group['nesterov']

                for p in group['params']:
                    g = p.grad
                    if g is None:
                        continue

                    # d_p starts as grad
                    d_p = g.copy()

                    # Classic L2 weight decay (adds to gradient)
                    if weight_decay != 0.0:
                        # d_p = d_p + weight_decay * p
                        d_p += weight_decay * p.data

                    if momentum != 0.0:
                        st = self.state[p]
                        if 'momentum_buffer' not in st:
                            # buf = d_p.clone()
                            buf = st['momentum_buffer'] = d_p.copy()
                        else:
                            buf = st['momentum_buffer']
                            # buf = momentum*buf + (1-dampening)*d_p
                            buf *= momentum
                            buf += (1 - dampening) * d_p

                        if nesterov:
                            # d_p = d_p + momentum*buf
                            d_p = d_p + buf * momentum
                        else:
                            d_p = buf

                    # p = p - lr * d_p
                    p.add_(d_p, alpha=-lr)
