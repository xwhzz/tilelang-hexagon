"""Report possible Hexagon HVX qfloat spills in an object or FastRPC skel.

Run with the SDK's HEXAGON_TOOLS_ROOT set, or put hexagon-llvm-objdump on
PATH. Build with debug lines for source locations. Exit 1 for findings.

A v79 qfloat can carry precision that vmem does not save. Look for stack
stores before conversion to sf/hf, even if no matching load is visible.
Inspect the use of each reload. A constant can survive intact, a store
can be dead, and a load may be used only as bits.

Follow straight-line register definitions and SP plus constant byte offsets
in SDK objdump order, with 128-byte vectors. Branches, predicates and
loops can hide a definition or pair unrelated accesses. Calls kill vector and
scratch register facts. Dynamic addresses, arbitrary shuffles and
non-stack saves are outside the scan.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess
from collections.abc import Iterable


@dataclass
class Spill:
    function: str
    address: int
    source: str
    register: str
    kind: str
    producer: int
    offset: int
    reloads: list[tuple[int, str]] = field(default_factory=list)

    def __str__(self):
        loads = ", ".join(f"{pc:#x} into {reg}" for pc, reg in self.reloads) or "not found"
        return (
            f"{self.function} {self.address:#x} ({self.source}) "
            f"{self.register}.{self.kind} from {self.producer:#x} stored at sp{self.offset:+#x}, reload {loads}"
        )


_LABEL = re.compile(r"^([\da-fA-F]+) <(.+)>:$")
_INSN = re.compile(r"^([\da-fA-F]+):\s+(.+)$")
_LINE = re.compile(r"^(.+:\d+)(?: \(discriminator \d+\))?$")
_WRITE = re.compile(r"([rv]\d+)(?::(\d+))?(?:\.(\w+))?(?:,p\d+)?\s*[-+&|^]?=\s*(.*)")
_IMM = r"#{1,2}(-?(?:0x[\da-fA-F]+|\d+))"
_ADD = re.compile(rf"(add|sub)\((r\d+),\s*{_IMM}\)")
_MEM = rf"vmemu?\((r\d+)(?:(\+\+?){_IMM})?\)(?::\w+)?"
_LOAD = re.compile(_MEM)
_STORE = re.compile(rf"{_MEM}\s*=\s*(v\d+)(\.new)?")
_PREDICATE = re.compile(r"^if\s*\((?:[^()]|\([^)]*\))*\)\s*")


def _packets(lines):
    function = source = "?"
    packet = []
    for line in lines:
        line = line.strip()
        if match := _LABEL.fullmatch(line):
            function, source = match[2], "?"
        elif match := _INSN.fullmatch(line):
            pc, op = int(match[1], 16), match[2]
            # Duplex scalar instructions share an address. Ignore branch
            # annotations, which can contain arbitrary demangled names.
            body = op.partition("}")[0].partition(" <")[0].lstrip("{ ")
            for part in body.split(";"):
                packet.append((pc, source, part.strip()))
            if "}" in op:
                yield function, packet
                packet = []
        elif match := _LINE.fullmatch(line):
            source = match[1]


def _stack_address(rhs, bases):
    if match := _ADD.fullmatch(rhs):
        op, reg, imm = match.groups()
        if reg in bases:
            return bases[reg] + (1 if op == "add" else -1) * int(imm, 0)
    return bases.get(rhs)


def _slot(mem, bases, writes):
    if mem[1] in bases:
        # The immediate of vmem counts vectors, unlike a scalar add.
        base = bases[mem[1]]
        displacement = 128 * int(mem[3] or "0", 0)
        if mem[2] == "++":
            writes[mem[1]] = base + displacement
            return base
        return base + displacement
    return None


def find_spills(lines: Iterable[str]) -> list[Spill]:
    """Scan the lines of hexagon-llvm-objdump -dl --no-show-raw-insn."""
    findings = []
    function = None
    bases = {}
    vectors = {}
    slots = {}
    for name, packet in _packets(lines):
        if name != function:
            function = name
            bases = {"r29": 0}
            vectors.clear()
            slots.clear()

        # All reads see the packet's input registers except for explicit
        # forwarding. The store may be printed before its producer.
        scalar_writes = {}
        vector_writes = {}
        stores = []
        call = False
        fallthrough = True
        for pc, source, raw in packet:
            op = _PREDICATE.sub("", raw)
            if raw == op and op.startswith(("jump ", "jumpr ", "dealloc_return")):
                fallthrough = False
            if store := _STORE.fullmatch(op):
                stores.append((pc, source, store))
                continue
            if op.startswith(("call ", "callr ")):
                call = True
            match = _WRITE.fullmatch(op)
            if not match:
                continue
            reg, low, suffix, rhs = match.groups()
            if reg.startswith("r"):
                scalar_writes[reg] = _stack_address(rhs, bases)
                if low:
                    scalar_writes["r" + low] = None
                continue

            value = (suffix, pc) if suffix in ("qf16", "qf32") else vectors.get(rhs)
            vector_writes[reg] = value
            if low:
                vector_writes["v" + low] = value
            if load := _LOAD.fullmatch(rhs):
                offset = _slot(load, bases, scalar_writes)
                if offset in slots:
                    slots[offset].reloads.append((pc, reg))
                if suffix == "cur":
                    vectors.pop(reg, None)

        for pc, source, store in stores:
            offset = _slot(store, bases, scalar_writes)
            if offset is None:
                continue
            slots.pop(offset, None)
            reg = store[4]
            value = (vector_writes if store[5] else vectors).get(reg)
            if value:
                kind, producer = value
                slots[offset] = Spill(function, pc, source, reg, kind, producer, offset)
                findings.append(slots[offset])

        if "r29" in scalar_writes or any(op.startswith("allocframe") for _, _, op in packet):
            # The compiler realigns the frame to a vector boundary.
            bases = {"r29": 0}
            slots.clear()
        else:
            for reg, address in scalar_writes.items():
                if address is None:
                    bases.pop(reg, None)
                else:
                    bases[reg] = address
        vectors.update(vector_writes)
        if call or not fallthrough:
            vectors.clear()
        if call:
            bases = {reg: addr for reg, addr in bases.items() if 16 <= int(reg[1:]) <= 27 or reg in ("r29", "r30")}

    if function is None:
        raise ValueError("no Hexagon packets in the disassembly")
    return findings


def scan(path: str | Path, objdump: str | None = None) -> list[Spill]:
    if not objdump:
        root = os.getenv("HEXAGON_TOOLS_ROOT")
        objdump = str(Path(root) / "Tools/bin/hexagon-llvm-objdump") if root else "hexagon-llvm-objdump"
    text = subprocess.check_output([objdump, "-dl", "--no-show-raw-insn", path], text=True)
    return find_spills(text.splitlines())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("objects", nargs="+", type=Path)
    parser.add_argument("--objdump", help="path to hexagon-llvm-objdump")
    args = parser.parse_args()
    found = False
    for path in args.objects:
        try:
            spills = scan(path, args.objdump)
        except (OSError, subprocess.CalledProcessError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
        print(f"{path}: {len(spills)} possible qfloat spills")
        for spill in spills:
            print(spill)
        found |= bool(spills)
    return int(found)


if __name__ == "__main__":
    raise SystemExit(main())
