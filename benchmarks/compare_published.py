# SPDX-License-Identifier: MIT
"""Compare GPU renders with the published PHROG_structures PNGs; write per-structure metrics."""
import csv, json, gzip, sys
import numpy as np
from PIL import Image
rows = []
for r in csv.DictReader(open("sample.tsv"), delimiter="\t"):
    pub = np.asarray(Image.open(r["png"]).convert("RGB"), float)
    g = np.asarray(Image.open("gpu_" + r["png"]).convert("RGB"), float)
    atoms, chains = 0, set()
    with gzip.open(r["pdb"], "rt") as f:
        for l in f:
            if l.startswith(("ATOM", "HETATM")):
                atoms += 1; chains.add(l[21])
    if pub.shape != g.shape:
        rows.append(dict(**r, atoms=atoms, chains=len(chains), psnr_db=None, note=f"shape {pub.shape} vs {g.shape}")); continue
    mse = ((pub - g) ** 2).mean()
    fp, fg = np.abs(pub - 255).sum(2) > 6, np.abs(g - 255).sum(2) > 6
    rows.append(dict(kind=r["kind"], pdb=r["pdb"], atoms=atoms, chains=len(chains),
                     psnr_db=round(99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse)), 2),
                     fg_iou=round(float((fp & fg).sum() / max((fp | fg).sum(), 1)), 4),
                     mean_abs_diff=round(float(np.abs(pub - g).mean()), 3)))
json.dump(rows, open("compare_published.json", "w"), indent=1)
ok = [x for x in rows if x["psnr_db"] is not None]
for kind in ("monomer", "oligomer"):
    p = np.array([x["psnr_db"] for x in ok if x["kind"] == kind]); a = np.array([x["atoms"] for x in ok if x["kind"] == kind])
    c = np.array([x["chains"] for x in ok if x["kind"] == kind])
    print(f"{kind}: n={len(p)} PSNR min {p.min():.1f} p5 {np.percentile(p,5):.1f} median {np.median(p):.1f} max {p.max():.1f}; "
          f"<40 dB: {(p<40).sum()}; atoms {a.min()}-{a.max()} (median {int(np.median(a))}); chains {c.min()}-{c.max()}")
bad = sorted(ok, key=lambda x: x["psnr_db"])[:8]
print("lowest:", [(x["pdb"].split("/")[-1], x["psnr_db"], x["fg_iou"]) for x in bad])
print("shape mismatches:", [x for x in rows if x["psnr_db"] is None][:5])
