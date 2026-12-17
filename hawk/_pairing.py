# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The check that the installed binding is a release this hawk was made for.

hawk's wheel states, in its own metadata, the range of ``raptor-backend`` releases it is released for; the binding states
the release it was built as. The two are compared on the first use of the binding, never at ``import hawk``, and a release
outside the range is refused by name. hawk holds no number of its own: the range is read from the installed metadata.
"""

from __future__ import annotations

from importlib import metadata

from .errors import HawkError

BINDING_PROJECT = "raptor-backend"


def _stated_range(distribution: metadata.Distribution):
    """The specifier set of the unconditional ``raptor-backend`` requirement of ``distribution``; a wheel with none is refused."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    for line in distribution.requires or ():
        requirement = Requirement(line)
        if (
            canonicalize_name(requirement.name) == BINDING_PROJECT
            and requirement.marker is None
        ):
            return requirement.specifier
    raise HawkError(
        f"hawk {distribution.version} states no {BINDING_PROJECT} range in its metadata: reinstall hawk"
    )


def require(binding) -> None:
    """Refuse by name when ``binding``'s release is outside the range hawk's installed metadata states.

    A source checkout has no installed metadata and nothing to compare with: it passes. A binding that states no release, or
    a release that is no version, is refused.
    """
    from packaging.version import InvalidVersion, Version

    try:
        distribution = metadata.distribution("hawk")
    except metadata.PackageNotFoundError:
        return
    stated = _stated_range(distribution)
    release = getattr(binding, "RELEASE", None)
    if not isinstance(release, str):
        raise HawkError(
            f"the installed binding states no release: install a {BINDING_PROJECT} inside {stated}"
        )
    try:
        parsed = Version(release)
    except InvalidVersion:
        raise HawkError(
            f"the installed binding states the release {release!r}, which is no version: install a {BINDING_PROJECT} inside {stated}"
        ) from None
    if not stated.contains(parsed, prereleases=True):
        raise HawkError(
            f"hawk {distribution.version} is released for {BINDING_PROJECT} {stated}; the installed binding is {release}: "
            f"install a matching {BINDING_PROJECT}"
        )
