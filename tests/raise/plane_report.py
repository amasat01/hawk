"""The correction planes a raised kernel's plane report declares, for the judges that build a kernel from the report."""
import dataclasses
import pathlib


def with_corrections(report: pathlib.Path, planes: dict) -> dict:
    """``planes`` with each plane whose line of ``report`` ends ``corrects <plane>`` declared as the correction of that plane."""
    out = dict(planes)
    for line in report.read_text().splitlines():
        fields = line.split()
        if len(fields) > 2 and fields[-2] == "corrects":
            out[fields[1]] = dataclasses.replace(out[fields[1]], companion_of=fields[-1])
    return out
