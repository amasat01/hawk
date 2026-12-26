# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The command line of hawk: ``python -m hawk derive`` writes and checks a derivative, ``cmake-dir`` names the CMake folder.

Exit status: 0 on success (or a current derivative), 1 when the library refuses a kernel or a derivative is stale, 2 on
a usage error.
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from pathlib import Path

from . import raising
from .errors import HawkError


def _parser() -> argparse.ArgumentParser:
    """The parser of every sub-command; a ``@file`` argument is read as one argument per line (a build's response file)."""
    parser = argparse.ArgumentParser(prog="python -m hawk")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cmake-dir", help="print the folder holding HawkDerive.cmake")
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


def main(argv: list[str] | None = None) -> int:
    """Run the command line; the exit status."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "cmake-dir":
        print(Path(__file__).parent / "cmake")
        return 0
    try:
        return (_check if args.check else _write)(args, parser)
    except HawkError as refusal:
        print(refusal, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
