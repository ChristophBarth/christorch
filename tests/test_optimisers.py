# test_optimizer_sgd.py
# You said you will add imports later, so this file intentionally omits them.
# Assumptions:
# - Parameter behaves like a Tensor with in-place ops add_/mul_, clone(), and a .grad attribute.
# - Parameter.zero_grad(set_to_none=...) exists.
# - SGD matches your implementation above.
import numpy as np
import pytest

from nn.parameter import Parameter
from optim.optimizers.sgd import SGD

# ----------------------------
# Optimizer base class tests
# ----------------------------


# test_optimizer_sgd.py
# NOTE: You said you'll add imports later.
# This file assumes:
# - Parameter has attribute `.data` (np.ndarray) and `.grad` (np.ndarray or None).
# - Parameter supports in-place ops used by SGD: add_, mul_, clone, and `zero_grad(set_to_none=...)`.
# - np.testing can compare Tensors/Parameters directly (it will see their array interface).

# ----------------------------
# Optimizer base class tests
# ----------------------------


def test_optimizer_single_iterable_creates_one_param_group_and_state_entries():
    p1 = Parameter(np.array([1.0], dtype=np.float32))
    p2 = Parameter(np.array([2.0], dtype=np.float32))

    opt = SGD([p1, p2], lr=0.1)

    assert isinstance(opt.param_groups, list)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]['params'] == [p1, p2]

    # defaults are applied to group
    assert opt.param_groups[0]['lr'] == 0.1
    assert opt.param_groups[0]['momentum'] == 0.0
    assert opt.param_groups[0]['dampening'] == 0.0
    assert opt.param_groups[0]['weight_decay'] == 0.0
    assert opt.param_groups[0]['nesterov'] is False

    # state exists for each param
    assert p1 in opt.state
    assert p2 in opt.state
    assert opt.state[p1] == {}
    assert opt.state[p2] == {}


def test_optimizer_param_groups_are_supported_and_hparams_are_group_specific():
    p1 = Parameter(np.array([1.0], dtype=np.float32))
    p2 = Parameter(np.array([2.0], dtype=np.float32))

    opt = SGD(
        [
            {'params': [p1], 'lr': 0.1},
            {'params': [p2], 'lr': 0.01, 'momentum': 0.9},
        ],
        lr=1.0,  # default should not override explicit group lr
        momentum=0.0,
    )

    assert len(opt.param_groups) == 2

    g0, g1 = opt.param_groups
    assert g0['params'] == [p1]
    assert g1['params'] == [p2]

    assert g0['lr'] == 0.1
    assert g1['lr'] == 0.01
    assert g1['momentum'] == 0.9

    # defaults should be filled in where missing
    assert g0['momentum'] == 0.0
    assert g0['weight_decay'] == 0.0
    assert g1['weight_decay'] == 0.0


def test_add_param_group_requires_params_key():
    opt = SGD([Parameter(np.array([1.0], dtype=np.float32))], lr=0.1)
    with pytest.raises(ValueError):
        opt.add_param_group({'lr': 0.01})


def test_add_param_group_params_must_be_iterable():
    opt = SGD([Parameter(np.array([1.0], dtype=np.float32))], lr=0.1)
    with pytest.raises(TypeError):
        opt.add_param_group({'params': 123, 'lr': 0.01})


def test_add_param_group_rejects_empty_params():
    opt = SGD([Parameter(np.array([1.0], dtype=np.float32))], lr=0.1)
    with pytest.raises(ValueError):
        opt.add_param_group({'params': [], 'lr': 0.01})


def test_repr_contains_class_name_and_num_param_groups():
    p1 = Parameter(np.array([1.0], dtype=np.float32))
    opt = SGD([p1], lr=0.1)
    s = repr(opt)
    assert 'SGD' in s
    assert 'param_groups=1' in s


def test_get_hparam_raises_clear_error():
    opt = SGD([Parameter(np.array([1.0], dtype=np.float32))], lr=0.1)
    group = opt.param_groups[0]
    assert opt.get_hparam(group, 'lr') == 0.1

    with pytest.raises(KeyError):
        opt.get_hparam(group, 'does_not_exist')


def test_zero_grad_set_to_none_true_sets_grad_to_none():
    p1 = Parameter(np.array([1.0], dtype=np.float32))
    p2 = Parameter(np.array([2.0], dtype=np.float32))
    p1.grad = np.array([3.0], dtype=np.float32)
    p2.grad = np.array([4.0], dtype=np.float32)

    opt = SGD([p1, p2], lr=0.1)
    opt.zero_grad(set_to_none=True)

    assert p1.grad is None
    assert p2.grad is None


def test_zero_grad_set_to_none_false_zeros_existing_grads():
    p1 = Parameter(np.array([1.0], dtype=np.float32))
    p2 = Parameter(np.array([2.0], dtype=np.float32))
    p1.grad = np.array([3.0], dtype=np.float32)
    p2.grad = np.array([4.0], dtype=np.float32)

    opt = SGD([p1, p2], lr=0.1)
    opt.zero_grad(set_to_none=False)

    np.testing.assert_allclose(p1.grad, np.zeros_like(p1.data))
    np.testing.assert_allclose(p2.grad, np.zeros_like(p2.data))


# ----------------------------
# SGD validate_hyperparams tests
# ----------------------------


@pytest.mark.parametrize(
    'kwargs, exc',
    [
        ({'lr': -1.0, 'momentum': 0.0, 'dampening': 0.0, 'weight_decay': 0.0, 'nesterov': False}, ValueError),
        ({'lr': 1e-3, 'momentum': -0.1, 'dampening': 0.0, 'weight_decay': 0.0, 'nesterov': False}, ValueError),
        ({'lr': 1e-3, 'momentum': 0.1, 'dampening': -0.1, 'weight_decay': 0.0, 'nesterov': False}, ValueError),
        ({'lr': 1e-3, 'momentum': 0.1, 'dampening': 0.0, 'weight_decay': -0.1, 'nesterov': False}, ValueError),
    ],
)
def test_sgd_validate_hyperparams_rejects_negative_values(kwargs, exc):
    with pytest.raises(exc):
        SGD([Parameter(np.array([1.0], dtype=np.float32))], **kwargs)


def test_sgd_validate_hyperparams_rejects_extra_keys_in_param_group():
    p = Parameter(np.array([1.0], dtype=np.float32))
    opt = SGD([p], lr=0.1)
    with pytest.raises(KeyError):
        opt.add_param_group({'params': [p], 'lr': 0.1, 'extra': 123})


def test_sgd_validate_hyperparams_nesterov_requires_momentum_and_zero_dampening():
    p = Parameter(np.array([1.0], dtype=np.float32))

    with pytest.raises(ValueError):
        SGD([p], lr=0.1, momentum=0.0, dampening=0.0, nesterov=True)

    with pytest.raises(ValueError):
        SGD([p], lr=0.1, momentum=0.9, dampening=0.1, nesterov=True)

    SGD([p], lr=0.1, momentum=0.9, dampening=0.0, nesterov=True)


# ----------------------------
# SGD step() behavior tests
# ----------------------------


def test_sgd_step_skips_params_with_no_grad():
    p = Parameter(np.array([1.0], dtype=np.float32))
    p.grad = None

    opt = SGD([p], lr=0.1)

    before = p.copy()
    opt.step()
    after = p

    np.testing.assert_allclose(after, before)


def test_sgd_step_plain_updates_param_by_lr_times_grad():
    # p = 1.0, grad = 2.0, lr = 0.1 -> p_new = 0.8
    p = Parameter(np.array([1.0], dtype=np.float32))
    p.grad = np.array([2.0], dtype=np.float32)

    opt = SGD([p], lr=0.1)
    opt.step()

    np.testing.assert_allclose(p, np.array([0.8], dtype=np.float32), rtol=0, atol=1e-6)


def test_sgd_step_weight_decay_adds_to_gradient_l2_style():
    # d_p = grad + wd * p
    # p=1, grad=2, wd=0.5 => d_p = 2.5
    # p_new = 1 - 0.1*2.5 = 0.75
    p = Parameter(np.array([1.0], dtype=np.float32))
    p.grad = np.array([2.0], dtype=np.float32)

    opt = SGD([p], lr=0.1, weight_decay=0.5)
    opt.step()

    np.testing.assert_allclose(p, np.array([0.75], dtype=np.float32), rtol=0, atol=1e-6)


def test_sgd_step_momentum_creates_and_updates_buffer():
    # step1:
    #   buf = grad
    #   p = 1 - 0.1*2 = 0.8
    # step2 (same grad):
    #   buf = 0.9*2 + 1*2 = 3.8
    #   p = 0.8 - 0.1*3.8 = 0.42
    p = Parameter(np.array([1.0], dtype=np.float32))
    p.grad = np.array([2.0], dtype=np.float32)

    opt = SGD([p], lr=0.1, momentum=0.9, dampening=0.0)

    opt.step()
    buf = opt.state[p]['momentum_buffer']
    np.testing.assert_allclose(p, np.array([0.8], dtype=np.float32), rtol=0, atol=1e-6)
    np.testing.assert_allclose(buf, np.array([2.0], dtype=np.float32), rtol=0, atol=1e-6)

    p.grad = np.array([2.0], dtype=np.float32)
    opt.step()
    buf = opt.state[p]['momentum_buffer']
    np.testing.assert_allclose(p, np.array([0.42], dtype=np.float32), rtol=0, atol=1e-6)
    np.testing.assert_allclose(buf, np.array([3.8], dtype=np.float32), rtol=0, atol=1e-6)


def test_sgd_step_dampening_scales_grad_contribution_to_buffer():
    # step1: buf=2, p=0.8
    # step2: buf=0.9*2 + (1-0.5)*2 = 2.8, p=0.52
    p = Parameter(np.array([1.0], dtype=np.float32))
    p.grad = np.array([2.0], dtype=np.float32)
    opt = SGD([p], lr=0.1, momentum=0.9, dampening=0.5)

    opt.step()
    p.grad = np.array([2.0], dtype=np.float32)
    opt.step()

    buf = opt.state[p]['momentum_buffer']
    np.testing.assert_allclose(p, np.array([0.52], dtype=np.float32), rtol=0, atol=1e-6)
    np.testing.assert_allclose(buf, np.array([2.8], dtype=np.float32), rtol=0, atol=1e-6)


def test_sgd_step_nesterov_uses_lookahead_gradient():
    # step1:
    #   buf = grad = 2
    #   d_p = grad + momentum*buf = 2 + 0.9*2 = 3.8
    #   p = 1 - 0.1*3.8 = 0.62
    p = Parameter(np.array([1.0], dtype=np.float32))
    p.grad = np.array([2.0], dtype=np.float32)
    opt = SGD([p], lr=0.1, momentum=0.9, dampening=0.0, nesterov=True)

    opt.step()
    buf = opt.state[p]['momentum_buffer']

    np.testing.assert_allclose(p, np.array([0.62], dtype=np.float32), rtol=0, atol=1e-6)
    np.testing.assert_allclose(buf, np.array([2.0], dtype=np.float32), rtol=0, atol=1e-6)


def test_sgd_step_respects_param_groups_different_lrs():
    p1 = Parameter(np.array([1.0], dtype=np.float32))
    p2 = Parameter(np.array([1.0], dtype=np.float32))
    p1.grad = np.array([1.0], dtype=np.float32)
    p2.grad = np.array([1.0], dtype=np.float32)

    opt = SGD(
        [
            {'params': [p1], 'lr': 0.1},
            {'params': [p2], 'lr': 0.01},
        ],
        lr=1.0,
    )
    opt.step()

    np.testing.assert_allclose(p1, np.array([0.9], dtype=np.float32), rtol=0, atol=1e-6)
    np.testing.assert_allclose(p2, np.array([0.99], dtype=np.float32), rtol=0, atol=1e-6)


def test_sgd_step_runs_under_no_grad_and_does_not_build_graph():
    # This assumes your Tensor/Parameter exposes `_autograd_ctx` like your earlier snippets.
    # If this attribute does not exist in your framework, this test *should* fail loudly
    # (per your request: no masking via hasattr checks).
    p = Parameter(np.array([1.0], dtype=np.float32))
    p.grad = np.array([2.0], dtype=np.float32)

    opt = SGD([p], lr=0.1)

    before_ctx = p._autograd_ctx
    opt.step()
    after_ctx = p._autograd_ctx

    assert after_ctx == before_ctx
