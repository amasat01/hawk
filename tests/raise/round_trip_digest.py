"""The round trip's judge: for each line `name first.ir second.ir` of the file given, whether the two
documents (each with the plane report beside it) have one digest. Prints `name same` or `name different`."""
import pathlib
import sys

from hawk import Grid, Terminated, _ir
from hawk.trace.kernel import Kernel

import ops_common
from plane_report import with_corrections


def digest_of(document: pathlib.Path) -> str:
    """The digest of the canonical form of the kernel a raised document and its plane report state."""
    roots = _ir.new_context().load(document.read_text())
    planes, axes = {}, []
    for line in document.with_suffix(".planes").read_text().splitlines():
        role, plane, dtype, *_ = line.split()
        if role == "axis":
            axes.append(plane if dtype == "dyn" else slice(plane, int(dtype)))
        elif role == "terminated":
            planes[plane] = Terminated
        else:
            planes[plane] = ops_common.declaration(role, plane, dtype)
    if axes:
        planes = {"sample": Grid[tuple(axes)], **planes}
    return _ir.digest(Kernel("round_trip", tuple(roots), with_corrections(document.with_suffix(".planes"), planes)).walk)


for line in pathlib.Path(sys.argv[1]).read_text().splitlines():
    name, first, second = line.split()
    same = digest_of(pathlib.Path(first)) == digest_of(pathlib.Path(second))
    print(f"{name} {'same' if same else 'different'}")
