"""Surfaces the messages a fit raised, in the order susieR raises them.

susieR reports through R's ``warning()`` and through its own ``message()`` lines, which start
with ``WARNING:`` or ``HINT:``. A warning of either kind becomes a :class:`SusieWarning`. A hint
and any other message goes to the ``pysusie`` logger at INFO level, because a default
``susie_rss`` call emits a hint every time and a warning would raise under ``-W error``. The text
is susieR's, unchanged.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar

logger = logging.getLogger("pysusie")

# One message as the Rust core returns it: R's condition class, "message" or "warning", and
# the text of conditionMessage().
Message = tuple[str, str]

_recorder: ContextVar[list[Message] | None] = ContextVar("pysusie_recorder", default=None)


class SusieWarning(UserWarning):
    """A warning susieR raised during a fit, with susieR's text."""


def is_warning(message: Message) -> bool:
    """Whether a message is an R ``warning()`` or one of susieR's ``WARNING:`` lines."""
    kind, text = message
    return kind == "warning" or text.startswith("WARNING:")


def emit(messages: Iterable[Message], *, stacklevel: int = 2) -> None:
    """Emit each message as a :class:`SusieWarning` or a log record, in order."""
    messages = list(messages)
    recorder = _recorder.get()
    if recorder is not None:
        recorder.extend(messages)
    for message in messages:
        if is_warning(message):
            warnings.warn(message[1], SusieWarning, stacklevel=stacklevel + 1)
        else:
            logger.info(message[1])


@contextmanager
def record() -> Generator[list[Message], None, None]:
    """Collect the raw messages of every fit in this context, beside their normal emission.

    ``susie_parity`` uses it to compare both kinds of message in one ordered list.
    """
    messages: list[Message] = []
    token = _recorder.set(messages)
    try:
        yield messages
    finally:
        _recorder.reset(token)
