import numpy as np

from christorch.nn.modules import (
    CrossEntropyLoss,
    LayerNorm,
    LeakyReLU,
    Linear,
    MAELoss,
    MSELoss,
    ReLU,
    Sequential,
    Sigmoid,
    Softmax,
    Tanh,
)
from christorch.tensor import Tensor

# ============================================================
# Activations
# ============================================================


def test_relu_forward_backward():
    x = Tensor([[-1.0, 0.0, 2.0]], requires_grad=True)
    y = ReLU()(x)

    assert isinstance(y, Tensor)
    np.testing.assert_allclose(y.data, [[0.0, 0.0, 2.0]])

    y.sum().backward()
    np.testing.assert_allclose(x.grad, [[0.0, 0.0, 1.0]])


def test_leakyrelu_forward_backward():
    x = Tensor([[-2.0, 0.0, 3.0]], requires_grad=True)
    m = LeakyReLU(negative_slope=0.1)
    y = m(x)

    np.testing.assert_allclose(y.data, [[-0.2, 0.0, 3.0]])

    y.sum().backward()
    np.testing.assert_allclose(x.grad, [[0.1, 0.1, 1.0]])


def test_tanh_forward_backward():
    x = Tensor([[0.2, -0.3]], requires_grad=True)
    y = Tanh()(x)

    np.testing.assert_allclose(y.data, np.tanh(x.data))

    y.sum().backward()
    expected = 1.0 - np.tanh(x.data) ** 2
    np.testing.assert_allclose(x.grad, expected, rtol=1e-5)


def test_sigmoid_forward_backward():
    x = Tensor([[0.5, -1.0]], requires_grad=True)
    y = Sigmoid()(x)

    sig = 1.0 / (1.0 + np.exp(-x.data))
    np.testing.assert_allclose(y.data, sig)

    y.sum().backward()
    np.testing.assert_allclose(x.grad, sig * (1.0 - sig), rtol=1e-5)


def test_softmax_forward():
    x = Tensor([[1.0, 2.0, 3.0]])
    y = Softmax(axis=-1)(x)

    z = x.data - x.data.max(axis=-1, keepdims=True)
    exp = np.exp(z)
    expected = exp / exp.sum(axis=-1, keepdims=True)

    np.testing.assert_allclose(y.data, expected)
    np.testing.assert_allclose(y.data.sum(axis=-1), [1.0])


# ============================================================
# Linear + Sequential
# ============================================================


def test_linear_forward():
    x = Tensor([[1.0, 2.0]])
    layer = Linear(2, 3)

    y = layer(x)
    assert y.shape == (1, 3)

    W = layer.weight.data
    b = layer.bias.data
    expected = x.data @ W.T + b

    np.testing.assert_allclose(y.data, expected)


def test_linear_backward():
    x = Tensor([[1.0, -1.0]], requires_grad=True)
    layer = Linear(2, 1)

    y = layer(x)
    y.sum().backward()

    # dL/dx = W
    np.testing.assert_allclose(x.grad, layer.weight.data)


def test_sequential_forward():
    model = Sequential(
        Linear(2, 4),
        ReLU(),
        Linear(4, 1),
    )

    x = Tensor([[1.0, 2.0]])
    y = model(x)

    assert isinstance(y, Tensor)
    assert y.shape == (1, 1)
    assert np.isfinite(y.data).all()


# ============================================================
# Losses
# ============================================================


def test_mse_loss_forward_backward():
    pred = Tensor([[1.0, 2.0]], requires_grad=True)
    target = Tensor([[0.0, 1.0]])

    loss = MSELoss()(pred, target)

    expected = ((pred.data - target.data) ** 2).mean()
    np.testing.assert_allclose(loss.data, expected)

    loss.backward()
    np.testing.assert_allclose(
        pred.grad,
        2.0 * (pred.data - target.data) / pred.data.size,
    )


def test_mae_loss_forward_backward():
    pred = Tensor([[1.0, -2.0]], requires_grad=True)
    target = Tensor([[0.0, 1.0]])

    loss = MAELoss()(pred, target)
    expected = np.abs(pred.data - target.data).mean()
    np.testing.assert_allclose(loss.data, expected)

    loss.backward()
    np.testing.assert_allclose(
        pred.grad,
        np.sign(pred.data - target.data) / pred.data.size,
    )


def test_cross_entropy_loss_forward():
    logits = Tensor([[2.0, 1.0, 0.1]], requires_grad=True)
    target = np.array([0])

    loss = CrossEntropyLoss()(logits, target)

    z = logits.data - logits.data.max(axis=1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    expected = -log_probs[0, 0]

    np.testing.assert_allclose(loss.data, expected)

    loss.backward()
    assert logits.grad.shape == logits.data.shape
    assert np.isfinite(logits.grad).all()


# ============================================================
# LayerNorm
# ============================================================


def test_layernorm_forward_backward():
    x = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    ln = LayerNorm(3)

    y = ln(x)

    mean = x.data.mean(axis=-1, keepdims=True)
    var = x.data.var(axis=-1, keepdims=True)
    expected = (x.data - mean) / np.sqrt(var + ln.eps)

    expected = expected * ln.gamma.data + ln.beta.data
    np.testing.assert_allclose(y.data, expected, rtol=1e-5)

    y.sum().backward()
    assert x.grad.shape == x.data.shape
    assert np.isfinite(x.grad).all()


# ============================================================
# Module mechanics
# ============================================================


def test_parameters_and_named_parameters():
    model = Sequential(
        Linear(2, 3),
        ReLU(),
        Linear(3, 1),
    )

    params = list(model.parameters())
    named = dict(model.named_parameters())

    assert len(params) == len(named)
    for name, p in named.items():
        assert isinstance(name, str)
        assert isinstance(p, Tensor)


def test_state_dict_roundtrip():
    model1 = Sequential(Linear(2, 3), Linear(3, 1))
    state = model1.state_dict()

    model2 = Sequential(Linear(2, 3), Linear(3, 1))
    model2.load_state_dict(state)

    for k, v in model2.state_dict().items():
        np.testing.assert_allclose(v.data, state[k].data)
