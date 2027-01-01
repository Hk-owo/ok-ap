import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps

_allowed_inputs: ContextVar[frozenset[str] | None] = ContextVar("allowed_inputs", default=None)


def serialized_input(method):
    """在当前交互实例的输入锁内执行完整操作。"""

    @wraps(method)
    def locked(self, *args, **kwargs):
        with self.input_lock:
            return method(self, *args, **kwargs)

    return locked


@contextmanager
def restrict_inputs(allowed: frozenset[str]):
    """Scope logical presses to the current executor call. Never restrict releases."""
    token = _allowed_inputs.set(allowed)
    try:
        yield
    finally:
        _allowed_inputs.reset(token)


@contextmanager
def allow_inputs(*controls: str):
    """Temporarily permit extra internal controls without widening unrestricted calls."""
    allowed = _allowed_inputs.get()
    if allowed is None:
        yield
        return
    token = _allowed_inputs.set(allowed | frozenset(controls))
    try:
        yield
    finally:
        _allowed_inputs.reset(token)


def require_input(control: str):
    allowed = _allowed_inputs.get()
    if allowed is not None and control not in allowed:
        raise PermissionError(f"Input {control!r} is disabled during this task")


class InputReleaseError(RuntimeError):
    """The original input device explicitly refused to release a held input."""


def release_held_input(interaction, key, *, mouse=False):
    """Cleanup also runs during cancellation. Only a definite refusal permits another up."""
    for _ in range(2):
        released = interaction.mouse_up(key=key) if mouse else interaction.send_key_up(key)
        if released is not False:
            return
    raise InputReleaseError(f"Could not release held input {key}")


@contextmanager
def hold_key(task, key):
    """Keep cleanup bound to the device that accepted the press, even after reconnect."""
    interaction = task.executor.interaction
    if task.send_key_down(key) is False:
        yield None
        return
    try:
        yield interaction
    finally:
        if task.executor.interaction is interaction:
            task.send_key_up(key)
        else:
            release_held_input(interaction, key)


def move_keys(self, keys, duration):
    """A partial chord must not leave any accepted direction held."""
    with ExitStack() as held:
        for key in keys:
            if held.enter_context(hold_key(self, key)) is None:
                return False
        time.sleep(duration)
    return True
