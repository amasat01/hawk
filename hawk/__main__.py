# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The command line of hawk: ``python -m hawk derive`` writes and checks a derivative, ``cmake-dir`` names the CMake folder,
``guide`` prints the usage guide and ``add-guide`` adds it to a project.

Only ``derive`` imports the compiled backend library, so the other words run in an install that has none.

Exit status: 0 on success (or a current derivative), 1 when the library refuses a kernel, a derivative is stale, the
guide is absent from the install or ``add-guide`` refuses to touch a file it did not write or one edited since, 2 on a
usage error or when ``add-guide`` has no terminal to ask and no ``--yes``.
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .errors import HawkError

if TYPE_CHECKING:
    from . import raising

#: The folder holding the usage guide, ``SKILL.md``, inside this install.
_GUIDE = Path(__file__).parent / "guide"
#: The reference index of every public name, inside this install.
_INDEX = Path(__file__).parent / "reference.jsonl"


def _parser() -> argparse.ArgumentParser:
    """The parser of every sub-command; a ``@file`` argument is read as one argument per line (a build's response file)."""
    parser = argparse.ArgumentParser(
        prog="python -m hawk",
        epilog="The usage guide: python -m hawk guide prints it, python -m hawk add-guide adds it to your project.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cmake-dir", help="print the folder holding HawkDerive.cmake")
    commands.add_parser(
        "guide",
        help="print the usage guide, after one line naming where the guide and the reference index are installed",
    )
    add_guide = commands.add_parser(
        "add-guide",
        help="add the usage guide to the project in the current folder: .agents/skills/hawk/ and a marked section of "
        "AGENTS.md; prints what it will write and asks first",
    )
    add_guide.add_argument(
        "--yes",
        action="store_true",
        help="write without asking; needed when no terminal is there to ask",
    )
    add_guide.add_argument(
        "--remove",
        action="store_true",
        help="remove what add-guide wrote; refuses when a file was edited since",
    )
    derive = commands.add_parser(
        "derive",
        fromfile_prefix_chars="@",
        help="write the derivative of a kernel as C++, or check that a written one is current",
    )
    derive.add_argument(
        "items",
        nargs="+",
        metavar="ITEM",
        help="source... kernel; with --check: derivative file, then source...; a source is a file or file:first-last",
    )
    derive.add_argument(
        "--wrt", help="comma-separated names of the inputs to differentiate"
    )
    derive.add_argument(
        "--direction", choices=("forward", "reverse"), default="forward"
    )
    derive.add_argument("--name", help="name of the written function")
    derive.add_argument(
        "-I", dest="include", action="append", default=[], metavar="DIR"
    )
    derive.add_argument(
        "-D", dest="define", action="append", default=[], metavar="N[=V]"
    )
    derive.add_argument("--std", help="language standard of the build")
    derive.add_argument(
        "-o", dest="out", help="write the text to this file, only if its bytes differ"
    )
    derive.add_argument(
        "--depfile",
        help="with -o, write a make dependency file for the output: the source files and headers the raise read",
    )
    derive.add_argument(
        "--check",
        action="store_true",
        help="exit 0 if the derivative file is current, 1 with the command that regenerates it if not",
    )
    return parser


#: A source argument naming a portion of a file: ``file:first-last``, the lines counted from 1.
_PORTION = re.compile(r"(?P<path>.+):(?P<first>\d+)-(?P<last>\d+)")


def _source(item: str) -> Path | raising.Portion:
    """The source an argument names: a file, or a portion of one written ``file:first-last``."""
    from . import raising

    found = _PORTION.fullmatch(item)
    if found is None:
        return Path(item)
    return raising.Portion(found["path"], int(found["first"]), int(found["last"]))


def _write_unless_same(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` unless it holds these bytes already, so that a build sees no change."""
    data = text.encode()
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def _depfile_text(out: str, files: tuple[str, ...]) -> str:
    """A make rule saying ``out`` depends on ``files``; a space in a name is written ``\\ `` and a dollar ``$$``."""
    escaped = [name.replace(" ", "\\ ").replace("$", "$$") for name in (out, *files)]
    return f"{escaped[0]}: {' '.join(escaped[1:])}\n"


def _write(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Write the derivative to stdout or, when its bytes differ, to ``-o``."""
    from . import raising

    *sources, kernel = args.items
    if not sources or not args.wrt:
        parser.error("derive needs a source file, a kernel and --wrt")
    if args.depfile and not args.out:
        parser.error(
            "--depfile needs -o: the dependency file is written for the output"
        )
    text, closure = raising.derive_with_closure(
        [_source(s) for s in sources],
        kernel,
        wrt=args.wrt.split(","),
        direction=args.direction,
        name=args.name,
        include=args.include,
        define=args.define,
        std=args.std,
    )
    if args.out is None:
        sys.stdout.write(text)
        return 0
    _write_unless_same(Path(args.out), text)
    if args.depfile:
        _write_unless_same(Path(args.depfile), _depfile_text(args.out, closure))
    return 0


def _check(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Exit status 0 when the derivative file is current, 1 with the regenerating command when stale."""
    from . import raising

    written, *sources = args.items
    if not sources:
        parser.error("derive --check needs a derivative file and a source file")
    if not Path(written).is_file():
        parser.error(f"{written} is not a file")
    text = Path(written).read_text()
    record = raising.derivative_record(text)
    if record is None:
        print(
            f"{written} has no record line; write it with: python -m hawk derive",
            file=sys.stderr,
        )
        return 1
    build = dict(include=args.include, define=args.define, std=args.std)
    if raising.derivative_is_current(text, [_source(s) for s in sources], **build):
        return 0
    command = [
        "python", "-m", "hawk", "derive", *sources, record.kernel,
        "--wrt", ",".join(record.wrt), "--direction", record.direction, "--name", record.name,
        *(f"-I{d}" for d in args.include), *(f"-D{d}" for d in args.define),
        *(["--std", args.std] if args.std else []), "-o", written,
    ]  # fmt: skip
    print(
        f"The derivative of {record.kernel} in {written} is stale; regenerate it with: {shlex.join(command)}",
        file=sys.stderr,
    )
    return 1


#: The first line of the section ``add-guide`` writes in a project's ``AGENTS.md``.
_SECTION_BEGIN = "<!-- hawk usage guide, written by python -m hawk add-guide -->"
#: The last line of that section: ``--remove`` deletes the section only while its text still has this digest.
_SECTION_END = (
    "<!-- end of the hawk usage guide; python -m hawk add-guide --remove deletes this section while it is unchanged "
    "(sha256 {digest}) -->"
)
#: The last line of a copy of the guide, written where the project's file system refuses a link.
_COPY_END = (
    "<!-- copied from hawk {version} by python -m hawk add-guide; python -m hawk add-guide --remove deletes this file "
    "while it is unchanged (sha256 {digest}) -->"
)
#: The digest a written end line carries, which says whether the text above it is unchanged.
_SEAL = re.compile(
    r"<!-- (?:end of the hawk usage guide;|copied from hawk) .*\(sha256 (?P<digest>[0-9a-f]{16})\) -->\n"
)


def _print_guide() -> int:
    """Print where the guide and the reference index are in this install, then the guide."""
    skill = _GUIDE / "SKILL.md"
    if not skill.is_file():
        print(
            f"The usage guide is not in this install: {skill} is absent.",
            file=sys.stderr,
        )
        return 1
    index = (
        f"the reference index is {_INDEX}"
        if _INDEX.is_file()
        else f"the reference index is not in this install ({_INDEX} is absent)"
    )
    print(f"The usage guide is {skill}; {index}.")
    sys.stdout.write(skill.read_text(encoding="utf-8"))
    return 0


def _digest(text: str) -> str:
    """The first 16 hexadecimal digits of the SHA-256 of ``text``, which an end line carries."""
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _is_sealed(text: str) -> bool:
    """Whether ``text`` ends with an end line whose digest is that of the text above it: written here, not edited."""
    last = text.rfind("<!-- ")
    found = _SEAL.fullmatch(text, last) if last >= 0 else None
    return found is not None and found["digest"] == _digest(text[:last])


def _skill_name(skill: str) -> str:
    """The ``name`` of the guide's front matter, which names the folder of ``.agents/skills`` it goes in."""
    _, front, _ = skill.split("---\n", 2)
    return next(
        line.split(":", 1)[1].strip()
        for line in front.splitlines()
        if line.startswith("name:")
    )


def _section() -> str:
    """The section ``add-guide`` writes in ``AGENTS.md``, from its first line to its end line."""
    body = (
        f"{_SECTION_BEGIN}\n"
        "## hawk\n"
        "\n"
        "This project uses hawk, a Python package that compiles and differentiates numerical kernels. Read its usage "
        "guide, `.agents/skills/hawk/SKILL.md`, before writing or changing code that uses it; `python -m hawk guide` "
        "prints the same guide.\n"
    )
    return body + _SECTION_END.format(digest=_digest(body)) + "\n"


def _find_section(text: str) -> tuple[int, int] | None:
    """Where the section ``add-guide`` wrote sits in ``text``: from its first line to after its end line."""
    begin = text.find(_SECTION_BEGIN + "\n")
    if begin < 0 or (begin > 0 and text[begin - 1] != "\n"):
        return None
    end_line = text.find("\n<!-- end of the hawk usage guide", begin)
    end = text.find("\n", end_line + 1) if end_line >= 0 else -1
    return (begin, end + 1) if end >= 0 else None


def _without_section(text: str, span: tuple[int, int]) -> str:
    """``text`` without the section at ``span`` and the one newline ``add-guide`` put before it."""
    before = text[: span[0]]
    return before[:-1] + text[span[1] :]


def _link_or_copy(folder: Path, skill: str) -> str:
    """Link ``folder`` to the guide folder of this install, or write a sealed copy of the guide there; what was done."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        folder.symlink_to(_GUIDE.resolve(), target_is_directory=True)
        return f"linked {folder} to {_GUIDE.resolve()}"
    except OSError:
        from . import __version__

        folder.mkdir()
        copy = skill if skill.endswith("\n") else skill + "\n"
        copy += _COPY_END.format(version=__version__, digest=_digest(copy)) + "\n"
        (folder / "SKILL.md").write_bytes(copy.encode())
        return f"copied the guide to {folder / 'SKILL.md'}, as this file system refused a link"


def _relink(folder: Path, skill: str) -> str:
    """Replace the sealed copy at ``folder`` with a link to the guide folder, or a fresh copy; what was done."""
    _remove_guide_folder(folder, "copied")
    return _link_or_copy(folder, skill)


def _delete(path: Path) -> str:
    """Delete the file at ``path``; what was done."""
    path.unlink()
    return f"deleted {path}"


def _guide_folder_state(folder: Path) -> str:
    """What ``.agents/skills/<name>`` is: ``absent``, ``linked`` (to this install's guide), ``copied`` (a sealed copy
    nobody edited) or ``other`` (anything ``add-guide`` did not write, or edited since)."""
    if folder.is_symlink():
        return "linked" if folder.resolve() == _GUIDE.resolve() else "other"
    if not folder.exists():
        return "absent"
    copy = folder / "SKILL.md"
    if (
        [entry.name for entry in folder.iterdir()] == ["SKILL.md"]
        and copy.is_file()
        and not copy.is_symlink()
    ):
        return "copied" if _is_sealed(copy.read_bytes().decode()) else "other"
    return "other"


def _remove_guide_folder(folder: Path, state: str) -> str:
    """Delete the link or the sealed copy at ``folder``, then the folders above it that are left empty; what was done."""
    if state == "linked":
        folder.unlink()
    else:
        (folder / "SKILL.md").unlink()
        folder.rmdir()
    for parent in (folder.parent, folder.parent.parent):
        if not any(parent.iterdir()):
            parent.rmdir()
    return f"removed {folder}"


def _addition_plan(project: Path, skill: str) -> tuple[list, list[str]]:
    """The steps that add the guide to ``project``, each a sentence and a function, and the refusals."""
    steps: list = []
    refusals: list[str] = []
    folder = Path(".agents", "skills", _skill_name(skill))
    state = _guide_folder_state(project / folder)
    if state == "absent":
        steps.append(
            (
                f"link {folder} to the guide folder of this install, {_GUIDE.resolve()} (a copy where a link is refused)",
                lambda: _link_or_copy(project / folder, skill),
            )
        )
    elif state == "copied":
        steps.append(
            (
                f"replace the copy of the guide in {folder} with a link to {_GUIDE.resolve()} (a fresh copy where a "
                "link is refused)",
                lambda: _relink(project / folder, skill),
            )
        )
    elif state == "other":
        refusals.append(
            f"{folder} exists and add-guide did not write it, or it was edited since; move it away first"
        )
    agents = project / "AGENTS.md"
    section = _section()
    if not agents.exists():
        steps.append(
            (
                "create AGENTS.md holding a section that points to the guide",
                lambda: _write_text(agents, section),
            )
        )
        return steps, refusals
    text = agents.read_bytes().decode()
    span = _find_section(text)
    if span is None and _SECTION_BEGIN in text:
        refusals.append(
            "AGENTS.md has the first line of the hawk section but no end line after it; mend it by hand first"
        )
    elif span is None:
        steps.append(
            (
                "add a section that points to the guide at the end of AGENTS.md",
                lambda: _write_text(agents, text + "\n" + section),
            )
        )
    elif text[span[0] : span[1]] != section:
        new_text = text[: span[0]] + section + text[span[1] :]
        steps.append(
            (
                "replace the hawk section of AGENTS.md",
                lambda: _write_text(agents, new_text),
            )
        )
    return steps, refusals


def _removal_plan(project: Path, skill: str) -> tuple[list, list[str]]:
    """The steps that remove what ``add-guide`` wrote in ``project``, each a sentence and a function, and the refusals."""
    steps: list = []
    refusals: list[str] = []
    folder = Path(".agents", "skills", _skill_name(skill))
    state = _guide_folder_state(project / folder)
    if state in ("linked", "copied"):
        what = "the link" if state == "linked" else "the copy of the guide"
        steps.append(
            (
                f"remove {what} {folder}",
                lambda: _remove_guide_folder(project / folder, state),
            )
        )
    elif state == "other":
        refusals.append(
            f"{folder} was not written by add-guide, or it was edited since; remove it by hand if it is not yours"
        )
    agents = project / "AGENTS.md"
    text = agents.read_bytes().decode() if agents.is_file() else ""
    span = _find_section(text)
    if span is None and _SECTION_BEGIN in text:
        refusals.append(
            "AGENTS.md has the first line of the hawk section but no end line after it; mend it by hand"
        )
    elif span is not None and not _is_sealed(text[span[0] : span[1]]):
        refusals.append(
            "the hawk section of AGENTS.md was edited since add-guide wrote it; remove it by hand"
        )
    elif span is not None and span == (0, len(text)):
        steps.append(
            (
                "delete AGENTS.md, which holds only the hawk section",
                lambda: _delete(agents),
            )
        )
    elif span is not None:
        new_text = _without_section(text, span)
        steps.append(
            (
                "remove the hawk section from AGENTS.md",
                lambda: _write_text(agents, new_text),
            )
        )
    return steps, refusals


def _write_text(path: Path, text: str) -> str:
    """Write ``text`` to ``path`` byte for byte; what was done."""
    path.write_bytes(text.encode())
    return f"wrote {path.name}"


def _add_guide(project: Path, *, remove: bool, yes: bool) -> int:
    """Add the guide to ``project``, or with ``remove`` take away what this command wrote, after showing the plan."""
    skill_path = _GUIDE / "SKILL.md"
    if not skill_path.is_file():
        print(
            f"The usage guide is not in this install: {skill_path} is absent.",
            file=sys.stderr,
        )
        return 1
    skill = skill_path.read_text(encoding="utf-8")
    steps, refusals = (_removal_plan if remove else _addition_plan)(project, skill)
    if refusals:
        for refusal in refusals:
            print(f"add-guide: {refusal}.", file=sys.stderr)
        print("Nothing was changed.", file=sys.stderr)
        return 1
    if not steps:
        print(
            "Nothing to remove." if remove else "The guide is in this project already."
        )
        return 0
    print(
        f"In {project}, python -m hawk add-guide{' --remove' if remove else ''} will:"
    )
    for sentence, _ in steps:
        print(f"  - {sentence}")
    if not yes:
        if sys.stdin is None or not sys.stdin.isatty():
            print(
                "No terminal to ask: nothing was changed. Run it again with --yes to make these changes.",
                file=sys.stderr,
            )
            return 2
        if input("Go ahead? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Nothing was changed.")
            return 0
    for _, step in steps:
        print(step())
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the command line; the exit status."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "cmake-dir":
        print(Path(__file__).parent / "cmake")
        return 0
    if args.command == "guide":
        return _print_guide()
    if args.command == "add-guide":
        return _add_guide(Path.cwd(), remove=args.remove, yes=args.yes)
    try:
        return (_check if args.check else _write)(args, parser)
    except HawkError as refusal:
        print(refusal, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
