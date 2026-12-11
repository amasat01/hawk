# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""hawk's refusals.

:class:`HawkError` is what every refusal raised by hawk, or relayed from a compiled
library, is.
"""

from collections.abc import Mapping

__all__ = ["HawkError", "ToolchainAbsent"]


class HawkError(Exception):
    """A refusal, with a sentence that names the thing and the way out.

    A refusal relayed from a compiled library keeps the library's ``code`` (a short word a
    caller may act on); one hawk raises itself has ``code`` ``None``.
    """

    code = None


class ToolchainAbsent(HawkError):  # noqa: N818 - the public name callers catch
    """The machine lacks a tool a build needs; ``toolchain`` names which, as a library states it."""

    def __init__(self, message: str = "", *, toolchain: str = "") -> None:
        """Make the refusal with its ``message`` and the name of the missing ``toolchain``."""
        super().__init__(message)
        self.toolchain = toolchain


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
