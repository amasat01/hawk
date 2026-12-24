# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""How many values a kernel's emitted PTX keeps live at once.

PTX names every value and leaves the registers to ptxas, so this counts what the emitted code needs, where the count ptxas
reports is what it chose to use. A value is live at an instruction when a path from there reads it before writing it: the
sets are the least fixed point of ``live(i) = reads(i) | (live after i - writes(i))`` over the control flow, so the answer
depends on the text alone. Values are counted in 32-bit words, predicates not at all (they have a register file of their
own). A guarded instruction may leave its result unwritten, so it does not end the old value's life."""

import re

_REGISTER = re.compile(r"%[A-Za-z_]+\d+")
_BANK = re.compile(r"\.reg\s+\.(?:[a-z]*?)(pred|\d+)\s+(%[A-Za-z_]+)<\d+>;")
_LABEL = re.compile(r"(\$\w+):")
_GUARD = re.compile(r"@!?(%[A-Za-z_]+\d+)\s+")


def live_words(text: str) -> tuple[int, int]:
    """``(the most words live anywhere, the most live inside the longest loop)`` of the one entry of ``text``; the second is
    0 when the entry has no loop. A call or an indexed branch, whose reads or targets this does not follow, is refused."""
    instructions, labels, words = _entry(text)
    reads, writes, after = [], [], []
    for at, instruction in enumerate(instructions):
        guard = _GUARD.match(instruction)
        operation, _, operands = instruction[guard.end() if guard else 0 :].partition(
            " "
        )
        if operation.startswith(("call", "brx")):
            raise ValueError(f"live_words does not follow {instruction!r}")
        first, _, rest = operands.partition(",")
        stores = operation.startswith(("st.", "bra", "ret"))
        used = set(_REGISTER.findall(operands if stores else rest))
        made = set() if stores else set(_REGISTER.findall(first))
        follow = [] if operation.startswith("ret") else [at + 1]
        if operation.startswith("bra"):
            target = labels[re.search(r"\$\w+", operands)[0]]
            follow = [target, at + 1] if guard else [target]
        reads.append(used | {guard[1]} if guard else used)
        writes.append(set() if guard else made)
        after.append([to for to in follow if to < len(instructions)])
    live = [set() for _ in instructions]
    moved = True
    while moved:
        moved = False
        for at in reversed(range(len(instructions))):
            here = reads[at] | (
                set().union(*(live[to] for to in after[at])) - writes[at]
            )
            if here != live[at]:
                live[at], moved = here, True
    held = [sum(words[re.sub(r"\d+$", "", name)] for name in names) for names in live]
    loops = [(to, at) for at, targets in enumerate(after) for to in targets if to <= at]
    if not loops:
        return max(held), 0
    head, end = max(loops, key=lambda loop: loop[1] - loop[0])
    return max(held), max(held[head : end + 1])


def _entry(text: str) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """``(the instructions of the entry's body, {label: the instruction it stands before}, {register bank: words of one of
    its values})``."""
    bodies = re.findall(r"^\{\n(.*?)^\}", text, re.M | re.S)
    if len(bodies) != 1:
        raise ValueError(
            f"live_words reads a text of one entry, got {len(bodies)} bodies"
        )
    instructions, labels, words = [], {}, {}
    for line in bodies[0].splitlines():
        line = line.partition("//")[0].strip()
        if bank := _BANK.match(line):
            words[bank[2]] = 0 if bank[1] == "pred" else max(1, int(bank[1]) // 32)
        elif label := _LABEL.match(line):
            labels[label[1]] = len(instructions)
        elif line and not line.startswith("."):
            instructions.append(line)
    return instructions, labels, words
