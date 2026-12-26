# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""hawk's refusals.

:class:`HawkError` is what every refusal raised by hawk, or relayed from a compiled
library, is.
"""

from collections.abc import Mapping

__all__ = ["BufferRequirementError", "FloatModeError", "HawkError", "LayoutWarning", "SettingError", "ShapeError",
           "ToolchainAbsentError"]


class HawkError(Exception):
    """A refusal, with a sentence that names the thing and the way out.

    A refusal relayed from a compiled library keeps the library's ``code`` (a short word a
    caller may act on); one hawk raises itself has ``code`` ``None``.
    """

    code = None


class ToolchainAbsentError(HawkError):
    """The machine lacks a tool a build needs; ``toolchain`` names which, as a library states it."""

    def __init__(self, message: str = "", *, toolchain: str = "") -> None:
        """Make the refusal with its ``message`` and the name of the missing ``toolchain``."""
        super().__init__(message)
        self.toolchain = toolchain


class SettingError(HawkError, ValueError):
    """A build setting outside its allowed values: a :class:`~hawk.HawkError` and a ``ValueError`` (both are caught)."""


class ShapeError(HawkError, ValueError):
    """A call whose arrays' shapes or layout fit no reading: a ``HawkError`` that a
    caller of a bridge may also catch as the ``ValueError`` a shape check raises."""


class FloatModeError(HawkError, TypeError, ValueError):
    """A call's floating arrays name no single float32/float64 build."""


class BufferRequirementError(HawkError):
    """A buffer failed a :class:`hawk.Requirements` check; the message has one ``"<check>: required <want>, got <have>"``
    clause for each check that failed."""


class LayoutWarning(UserWarning):
    """A bridge copied a caller's array to fit the kernel: a sample-major array made
    component-major, a non-contiguous array made contiguous, or a float array cast up
    to the call's mode. Filterable like any warning;
    ``warnings.filterwarnings("error", category=LayoutWarning)`` makes every such copy
    an error."""


def refuse_moved_keywords(owner: str, options: Mapping, moved: Mapping[str, str]) -> None:
    """Refuse the keywords in ``options`` that ``owner`` took in an earlier release, each by name with its way out.

    ``moved`` maps such a keyword to the sentence that says what to write instead; any other keyword left in ``options`` is
    refused as a :class:`TypeError` does, naming it.
    """
    named = [f"{word}= is not taken; {moved[word]}" for word in options if word in moved]
    if named:
        raise HawkError(f"{owner}: " + ". ".join(named))
    if options:
        raise TypeError(f"{owner}() got an unexpected keyword argument {next(iter(options))!r}")
