from contextlib import contextmanager

_RECORDING_GRAD = True


def is_recording_grad() -> bool:
    """Return whether autograd graph recording is currently enabled."""
    return _RECORDING_GRAD


@contextmanager
def set_recording_grad(mode: bool):
    """Temporarily set gradient recording mode."""
    global _RECORDING_GRAD
    prev = _RECORDING_GRAD
    _RECORDING_GRAD = mode
    try:
        yield
    finally:
        _RECORDING_GRAD = prev


@contextmanager
def no_grad():
    """Context manager that disables autograd graph recording inside the block."""
    with set_recording_grad(False):
        yield
