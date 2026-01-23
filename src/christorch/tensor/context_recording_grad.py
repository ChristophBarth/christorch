from contextlib import contextmanager

_RECORDING_GRAD = True


def is_recording_grad() -> bool:
    return _RECORDING_GRAD


@contextmanager
def set_recording_grad(mode: bool):
    global _RECORDING_GRAD
    prev = _RECORDING_GRAD
    _RECORDING_GRAD = mode
    try:
        yield
    finally:
        _RECORDING_GRAD = prev


@contextmanager
def no_grad():
    with set_recording_grad(False):
        yield
