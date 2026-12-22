"""CPU topology of the benchmark machine: map logical CPUs to physical cores and core types (Windows only).

Shows that the pinned logical CPUs of the benchmark (1 and 4 threads) lie on distinct physical cores of the
fastest core class. Windows API GetLogicalProcessorInformationEx(RelationProcessorCore): one record per
physical core with its EfficiencyClass (higher = faster core class) and the logical CPUs (group mask) that
belong to it.

Usage (from the project root, on Windows):
    python scripts/cpu_topology_windows.py
Output: results/analyses/cpu_topology.json (the values of the paper are in results/measurements/cpu_topology.json).
"""
import argparse
import ctypes
import json
import platform
import sys
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from statickd.paths import ANALYSES_DIR  # noqa: E402

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
RelationProcessorCore = 0
size = wintypes.DWORD(0)
k32.GetLogicalProcessorInformationEx(RelationProcessorCore, None, ctypes.byref(size))
buf = ctypes.create_string_buffer(size.value)
assert k32.GetLogicalProcessorInformationEx(RelationProcessorCore, buf, ctypes.byref(size)), ctypes.get_last_error()
cores, off = [], 0
raw = buf.raw
while off < size.value:
    rel = int.from_bytes(raw[off:off + 4], "little")
    sz = int.from_bytes(raw[off + 4:off + 8], "little")
    # PROCESSOR_RELATIONSHIP: Flags(1) EfficiencyClass(1) Reserved(20) GroupCount(2) GroupMask[]: Mask(8) Group(2) Reserved(6)
    body = off + 8
    flags, eff = raw[body], raw[body + 1]
    gcount = int.from_bytes(raw[body + 22:body + 24], "little")
    cpus = []
    for g in range(gcount):
        gm = body + 24 + 16 * g
        mask = int.from_bytes(raw[gm:gm + 8], "little")
        grp = int.from_bytes(raw[gm + 8:gm + 10], "little")
        cpus += [grp * 64 + i for i in range(64) if mask >> i & 1]
    cores.append({"logical_cpus": cpus, "efficiency_class": eff, "smt": bool(flags & 1)})
    off += sz
maxc = max(c["efficiency_class"] for c in cores)
for i, c in enumerate(cores):
    c["core_index"] = i
used = {"1 thread": [0], "4 threads": [0, 10, 12, 14], "default list (6)": [0, 10, 12, 14, 16, 18]}
check = {}
for name, lst in used.items():
    owners = [next(c["core_index"] for c in cores if cpu in c["logical_cpus"]) for cpu in lst]
    check[name] = {"cpus": lst, "physical_cores": owners, "distinct_cores": len(set(owners)) == len(owners),
                   "all_highest_class": all(cores[o]["efficiency_class"] == maxc for o in owners)}
out = {"machine": platform.processor(), "n_cores": len(cores), "n_logical": sum(len(c["logical_cpus"]) for c in cores),
       "classes": sorted({c["efficiency_class"] for c in cores}), "cores": cores, "pinning_check": check}
p = ANALYSES_DIR / "cpu_topology.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=1), encoding="utf8")
print(json.dumps(out, indent=1))
