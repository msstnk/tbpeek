"""Streaming opcode scan of the NAS-Bench-201 .pth pickle.

Static analysis only: walks the pickle opcode streams with
pickletools.genops. Nothing is imported, loaded or executed.

The file is a legacy torch.save artifact: three small pickle
streams (magic number, protocol version, sys_info) followed by
the main object pickle; raw tensor storage bytes trail after the
main stream's STOP opcode and are not parsed.
"""

from __future__ import annotations

import pickletools
import sys
import time
from collections import Counter

PTH = "data/curve_datasets/nasbench201/raw/NAS-Bench-201-v1_0-e61699.pth"


def scan_stream(data: bytes, label: str) -> tuple[int, Counter, Counter, int]:
    """Scan one pickle stream; return (end_offset, globals, opcodes, n_ops)."""
    globals_seen: Counter = Counter()
    opcodes: Counter = Counter()
    recent_strings: list[str] = []
    n_ops = 0
    end = 0
    t0 = time.time()
    last_report = 0
    for opcode, arg, pos in pickletools.genops(data):
        n_ops += 1
        end = pos + 1  # all opcodes' args are consumed before yield; STOP is 1 byte
        opcodes[opcode.name] += 1
        if opcode.name == "GLOBAL":
            globals_seen[arg] += 1
        elif opcode.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
            recent_strings.append(arg)
            if len(recent_strings) > 4:
                recent_strings.pop(0)
        elif opcode.name == "STACK_GLOBAL":
            if len(recent_strings) >= 2:
                globals_seen[f"{recent_strings[-2]} {recent_strings[-1]}"] += 1
        if pos - last_report >= 200_000_000:
            last_report = pos
            dt = time.time() - t0
            print(
                f"[{label}] progress {pos / 1e9:.2f} GB, {n_ops / 1e6:.0f}M ops, "
                f"{dt:.0f}s, {pos / max(dt, 1) / 1e6:.1f} MB/s",
                flush=True,
            )
        if opcode.name == "STOP":
            break
    print(f"[{label}] {n_ops:,} opcodes, stream size {end:,} bytes", flush=True)
    return end, globals_seen, opcodes, n_ops


def main() -> None:
    with open(PTH, "rb") as f:
        data = f.read()
    print(f"file: {len(data) / 1e9:.2f} GB read into memory", flush=True)

    offset = 0
    all_globals: Counter = Counter()
    main_opcodes: Counter = Counter()
    for i, label in enumerate(("magic", "protocol", "sys_info", "main")):
        end, g, ops, _ = scan_stream(data[offset:], label)
        offset += end
        if label == "main":
            all_globals = g
            main_opcodes = ops
        else:
            print(f"[{label}] globals: {dict(g)}", flush=True)
    print(f"main stream ends at {offset / 1e9:.2f} GB; "
          f"trailing storage bytes: {(len(data) - offset) / 1e6:.1f} MB")
    print("\n== main-stream globals (module name -> count) ==")
    for gname, c in all_globals.most_common():
        print(f"{c:>10,}  {gname}")
    print("\n== notable main-stream opcodes ==")
    for name in (
        "REDUCE", "BUILD", "NEWOBJ", "NEWOBJ_EX", "OBJ", "INST",
        "EXT1", "EXT2", "EXT4", "GLOBAL", "STACK_GLOBAL", "BINPERSID",
        "BINFLOAT", "FLOAT", "NEWFLOAT", "BINBYTES", "SHORT_BINBYTES",
    ):
        if main_opcodes.get(name):
            print(f"{main_opcodes[name]:>12,}  {name}")
    print(f"distinct main-stream opcodes: {len(main_opcodes)}")


if __name__ == "__main__":
    sys.exit(main())
