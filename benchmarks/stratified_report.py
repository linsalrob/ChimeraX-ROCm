# SPDX-License-Identifier: MIT
"""Join CPU and GPU stratified timings and report speed-ups by lighting and size.
python3 stratified_report.py CPU_JSON GPU_JSON CPU_PROCESS_WALL GPU_PROCESS_WALL"""
import json, sys
import numpy as np
cpu, gpu = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
cpu_wall, gpu_wall = float(sys.argv[3]), float(sys.argv[4])
g = {r["pdb"]: r for r in gpu["rows"]}
rows = [(c, g[c["pdb"]]) for c in cpu["rows"] if c["pdb"] in g]
def band(a): return "<1k atoms" if a < 1000 else ("1k-5k" if a < 5000 else ">=5k")
print(f"{'stratum':34s} {'n':>4s} {'CPU s/img':>10s} {'GPU s/img':>10s} {'speed-up':>9s}  (medians; GPU save = gpu+encode+extract)")
groups = {}
for c, gg in rows:
    groups.setdefault(("lighting", c["lighting"]), []).append((c, gg))
    groups.setdefault(("atoms", band(c["atoms"])), []).append((c, gg))
for (kind, key), rs in sorted(groups.items()):
    ct = np.array([c["total_s"] for c, _ in rs]); gt = np.array([x["total_s"] for _, x in rs])
    print(f"{kind+': '+key:34s} {len(rs):4d} {np.median(ct):10.3f} {np.median(gt):10.3f} {np.median(ct)/np.median(gt):8.1f}x")
ct = sum(c["total_s"] for c, _ in rows); gt = sum(x["total_s"] for _, x in rows)
print(f"\nsum over {len(rows)} structures: CPU {ct:.0f} s, GPU {gt:.1f} s ({ct/gt:.0f}x); "
      f"process wall incl. container+ChimeraX start: CPU {cpu_wall:.0f} s, GPU {gpu_wall:.1f} s ({cpu_wall/gpu_wall:.0f}x)")
enc = np.array([x.get("encode_s") or 0 for _, x in rows]); print(f"GPU path: PNG encode median {np.median(enc)*1000:.1f} ms, "
      f"GPU median {np.median([x.get('gpu_s') or 0 for _, x in rows])*1000:.1f} ms, open median {np.median([x['open_s'] for _, x in rows])*1000:.0f} ms")
# Pawsey SU (docs: CPU 1 SU/core-h on max(core,mem) fraction; GPU 64 SU per GCD-h); 8-core CPU job = 8 SU/h
print(f"SU estimate per image (Pawsey published rates; confirm with Pawsey): CPU 8 cores {8*cpu_wall/3600/len(rows):.4f}, "
      f"GPU 1 GCD {64*gpu_wall/3600/len(rows):.4f}")
