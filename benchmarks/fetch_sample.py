# SPDX-License-Identifier: MIT
"""Seeded random sample of PHROG_structures monomers and oligomers, with their published PNGs,
downloaded from the public bucket and verified against SHA256SUMS.
Usage: python3 fetch_sample.py N_MONO N_OLIGO SEED"""
import hashlib, os, random, sys, urllib.request
BASE = "https://projects.pawsey.org.au/phrogstructures-public/"
nm, no, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
sums = {}
for line in open("SHA256SUMS"):
    h, p = line.split()
    sums[p] = h
mono = sorted(p for p in sums if p.startswith("pdb/") and p.endswith(".pdb.gz"))
olig = sorted(p for p in sums if p.startswith("oligomer_pdb/") and p.endswith(".pdb.gz"))
rng = random.Random(seed)
pick = rng.sample(mono, nm) + rng.sample(olig, no)
bad = 0
with open("sample.tsv", "w") as out:
    out.write("kind\tpdb\tpng\n")
    for p in pick:
        png = p.replace("oligomer_pdb/", "oligomer_png/").replace("pdb/", "png/", 1) if p.startswith("pdb/") else p.replace("oligomer_pdb/", "oligomer_png/")
        png = png.replace(".pdb.gz", ".png")
        for f in (p, png):
            if not os.path.exists(f):
                os.makedirs(os.path.dirname(f), exist_ok=True)
                urllib.request.urlretrieve(BASE + f, f)
            if hashlib.sha256(open(f, "rb").read()).hexdigest() != sums.get(f):
                print("CHECKSUM MISMATCH", f); bad += 1
        out.write(f"{'oligomer' if p.startswith('oligomer') else 'monomer'}\t{p}\t{png}\n")
print(f"{len(pick)} structures, {bad} checksum mismatches")
