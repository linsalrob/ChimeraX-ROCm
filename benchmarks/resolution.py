# SPDX-License-Identifier: MIT
"""Save-only time against image size, lighting and structure, CPU (llvmpipe) or GPU (rocm backend).

  chimerax --offscreen --nogui --exit --script "resolution.py OUT_JSON cpu|gpu STRUCTURE..."

For each structure, lighting (default, full) and width (256 .. 4096, supersample 3), the save is
timed REPEATS times after one untimed warm-up save at that size; the median is reported.
"""
import json, os, statistics, sys, time
from chimerax.core.commands import run

out, mode, structs = sys.argv[1], sys.argv[2], sys.argv[3:]
WIDTHS = [int(w) for w in os.environ.get("RES_WIDTHS", "256,512,1024,2048,4096").split(",")]
REPEATS = int(os.environ.get("RES_REPEATS", "3"))
if mode == "gpu":
    run(session, "rocm backend on fallback false")
tmp = os.path.join(os.path.dirname(out) or ".", f"res_{mode}_{os.getpid()}.png")
rows = []
for s in structs:
    run(session, f"open {s}; color bfactor palette alphafold; set bgColor white; view")
    from chimerax.atomic import all_atoms
    natoms = len(all_atoms(session))
    for light in ("default", "full"):
        run(session, f"lighting {light}")
        for w in WIDTHS:
            run(session, f"save {tmp} width {w} supersample 3")             # warm-up
            ts = []
            for _ in range(REPEATS):
                t0 = time.perf_counter(); run(session, f"save {tmp} width {w} supersample 3"); ts.append(time.perf_counter() - t0)
            r = dict(mode=mode, structure=os.path.basename(s), atoms=natoms, lighting=light, width=w,
                     save_s=statistics.median(ts), all_s=ts)
            rows.append(r); print(json.dumps(r), flush=True)
            json.dump(rows, open(out, "w"), indent=1)
    run(session, "close all")
os.remove(tmp) if os.path.exists(tmp) else None
print("RES done", len(rows), flush=True)
