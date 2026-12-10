# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Splits the test suite into shards by test file, and checks that the shards together ran every test exactly once.

    python ci/shard.py files COUNT INDEX [--tests DIR]
    python ci/shard.py check COUNT DIR NAME

``files`` prints the test files of shard INDEX (0-based) of COUNT, one per line: the files under ``--tests`` sorted by path,
every COUNT-th one starting at INDEX. A file is never split, which is what the suite's ``--dist loadfile`` needs, and the
split depends on the file names alone, so every runner computes the same one.

``check`` reads what each shard of the configuration NAME left in ``DIR/shard-<NAME>-<INDEX>/``: ``ids-all.txt`` (the ids
pytest collects over the whole suite), ``ids-shard.txt`` (the ids it collects over the shard's files) and, for a shard that
ran, ``junit.xml``. A shard whose pass was remembered (a ``memo-hit`` file) ran nothing now and carries the two id files its
earlier pass stored. It fails unless every shard is there with both id files, every shard's whole collection is the same, the
shards' ids are non-empty, pairwise disjoint and together equal that whole collection, and each report of a shard that ran
holds one test case per id of its shard (a pass, a failure and a skip each count) and none that failed. A shard that
collects nothing, a file that falls between the shards, and a remembered shard whose whole collection differs from one
collected in this run cannot pass. Static: no imports of the suite. Exit 0 clean, 1 on any finding.
"""

import argparse
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

TEST_FILES = ("test_*.py", "*_test.py")
TEST_ID = re.compile(r"^\S+\.py::")


def shard_files(tests, count, index):
    """The test files under ``tests`` that belong to shard ``index`` of ``count``."""
    found = sorted(
        {str(p) for pattern in TEST_FILES for p in pathlib.Path(tests).rglob(pattern)}
    )
    return found[index::count]


def _ids(path):
    """The test ids in a ``pytest --collect-only -q`` listing."""
    return [
        line.strip()
        for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
        if TEST_ID.match(line)
    ]


def _report(path):
    """The number of tests in a junit report and the number of its cases that failed or errored.

    A module skipped while it was collected is reported as a case with an empty class name; it holds no test and
    has no collected id, so it is not counted as one.
    """
    root = ET.parse(path).getroot()
    tests = [case for case in root.iter("testcase") if case.get("classname")]
    return len(tests), len(root.findall(".//testcase/failure")) + len(
        root.findall(".//testcase/error")
    )


def check(count, folder, name):
    """The findings of the shards left in ``folder``, as a list of lines (empty when the shards are sound)."""
    findings = []
    whole, seen = None, set()
    for index in range(count):
        shard = pathlib.Path(folder) / f"shard-{name}-{index}"
        remembered = (shard / "memo-hit").is_file()
        needed = [shard / "ids-all.txt", shard / "ids-shard.txt"] + (
            [] if remembered else [shard / "junit.xml"]
        )
        missing = [p.name for p in needed if not p.is_file()]
        if missing:
            findings.append(f"shard {index}: missing {', '.join(missing)}")
            continue
        everything, own = _ids(needed[0]), _ids(needed[1])
        if not own:
            findings.append(f"shard {index}: collected no test")
        if whole is None:
            whole = set(everything)
        elif set(everything) != whole:
            findings.append(
                f"shard {index}: its whole collection differs from the first shard's"
            )
        if len(own) != len(set(own)):
            findings.append(f"shard {index}: an id is collected twice")
        shared = seen & set(own)
        if shared:
            findings.append(
                f"shard {index}: {len(shared)} ids already belong to an earlier shard, e.g. {sorted(shared)[0]}"
            )
        seen |= set(own)
        if not remembered:
            cases, failed = _report(needed[2])
            if cases != len(own):
                findings.append(
                    f"shard {index}: its report holds {cases} test cases for {len(own)} collected ids"
                )
            if failed:
                findings.append(f"shard {index}: {failed} test cases failed or errored")
    if whole is not None:
        lost = sorted(whole - seen)
        if lost:
            findings.append(
                f"{len(lost)} ids of the suite belong to no shard, e.g. {lost[0]}"
            )
        extra = sorted(seen - whole)
        if extra:
            findings.append(
                f"{len(extra)} ids of the shards are not in the suite, e.g. {extra[0]}"
            )
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="verb", required=True)
    files = sub.add_parser("files", help="the test files of one shard")
    files.add_argument("count", type=int)
    files.add_argument("index", type=int)
    files.add_argument("--tests", default="tests")
    checked = sub.add_parser(
        "check", help="every shard ran, and together they ran the whole suite once"
    )
    checked.add_argument("count", type=int)
    checked.add_argument("folder")
    checked.add_argument("name")
    args = parser.parse_args()
    if args.verb == "files":
        if not 0 <= args.index < args.count:
            parser.error("INDEX must be in [0, COUNT)")
        print("\n".join(shard_files(args.tests, args.count, args.index)))
        return 0
    findings = check(args.count, args.folder, args.name)
    print(
        "\n".join(findings)
        if findings
        else f"{args.count} shards: the whole suite, each test once"
    )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
