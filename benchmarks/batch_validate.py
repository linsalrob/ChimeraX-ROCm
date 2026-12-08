# SPDX-License-Identifier: MIT
"""Large-batch validation against the published PHROG_structures images.

  batch_validate.py sample SHA256SUMS N_MONO N_OLIGO SEED EXCLUDE_TSV OUT_TSV
      seeded sample (structures in EXCLUDE_TSV are skipped), dealt round-robin into chunks later
  batch_validate.py fetch SAMPLE_TSV CHUNK NCHUNKS SHA256SUMS WORKDIR
      download one chunk (structure + published PNG) into WORKDIR, verify SHA-256, write WORKDIR/chunk.tsv
  batch_validate.py cxc WORKDIR
      write WORKDIR/render.cxc with the production commands and absolute paths
  batch_validate.py compare WORKDIR OUT_JSON
      PSNR, foreground IoU and mean absolute difference of each GPU render against the published PNG

Inputs are fetched to node-local storage and discarded, so the batch costs no /scratch inodes
beyond one JSON and one tar of the GPU renders per chunk.
"""
import concurrent.futures as cf, csv, gzip, hashlib, json, os, random, sys, urllib.request

BASE = "https://projects.pawsey.org.au/phrogstructures-public/"


def png_of(p):
    if p.startswith("oligomer_pdb/"):
        return p.replace("oligomer_pdb/", "oligomer_png/").replace(".pdb.gz", ".png")
    return p.replace("pdb/", "png/", 1).replace(".pdb.gz", ".png")


def load_sums(path):
    sums = {}
    for line in open(path):
        h, p = line.split()
        sums[p] = h
    return sums


def sample(sums_path, nm, no, seed, exclude_tsv, out_tsv):
    sums = load_sums(sums_path)
    excl = {r["pdb"] for r in csv.DictReader(open(exclude_tsv), delimiter="\t")} if exclude_tsv != "-" else set()
    mono = sorted(p for p in sums if p.startswith("pdb/") and p.endswith(".pdb.gz") and p not in excl and png_of(p) in sums)
    olig = sorted(p for p in sums if p.startswith("oligomer_pdb/") and p.endswith(".pdb.gz") and p not in excl and png_of(p) in sums)
    rng = random.Random(seed)
    pick = [("monomer", p) for p in rng.sample(mono, nm)] + [("oligomer", p) for p in rng.sample(olig, no)]
    rng.shuffle(pick)                     # mix kinds and sizes before round-robin dealing
    with open(out_tsv, "w") as f:
        f.write("kind\tpdb\tpng\tpdb_sha256\tpng_sha256\n")
        for k, p in pick:
            f.write(f"{k}\t{p}\t{png_of(p)}\t{sums[p]}\t{sums[png_of(p)]}\n")
    print(f"{len(pick)} structures ({nm} monomers, {no} oligomers; pool {len(mono)} + {len(olig)}; excluded {len(excl)})")


def fetch(sample_tsv, chunk, nchunks, workdir):
    rows = list(csv.DictReader(open(sample_tsv), delimiter="\t"))[chunk::nchunks]
    os.makedirs(workdir, exist_ok=True)

    def get(rel, want):
        dst = os.path.join(workdir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(BASE + rel, dst)
                if hashlib.sha256(open(dst, "rb").read()).hexdigest() == want:
                    return True
            except Exception:
                pass
        return False
    bad = []
    with cf.ThreadPoolExecutor(16) as ex:
        futs = {ex.submit(get, r[c], r[c + "_sha256"]): (r, c) for r in rows for c in ("pdb", "png")}
        for f in cf.as_completed(futs):
            if not f.result():
                bad.append(futs[f][0]["pdb"])
    ok = [r for r in rows if r["pdb"] not in bad]
    with open(os.path.join(workdir, "chunk.tsv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(ok)
    print(f"chunk {chunk}/{nchunks}: {len(ok)} fetched and verified, {len(set(bad))} failed: {sorted(set(bad))[:5]}")


def cxc(workdir):
    with open(os.path.join(workdir, "render.cxc"), "w") as f:
        for r in csv.DictReader(open(os.path.join(workdir, "chunk.tsv")), delimiter="\t"):
            out = os.path.join(workdir, "gpu", r["png"])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            # production commands, unmodified apart from absolute paths
            f.write(f"open {os.path.join(workdir, r['pdb'])}\ncolor bfactor palette alphafold\nset bgColor white\nview\n"
                    f"save {out}  width 512 supersample 3\nclose all\n")


def compare(workdir, out_json):
    import numpy as np
    from PIL import Image
    rows = []
    for r in csv.DictReader(open(os.path.join(workdir, "chunk.tsv")), delimiter="\t"):
        atoms, chains = 0, set()
        with gzip.open(os.path.join(workdir, r["pdb"]), "rt") as f:
            for l in f:
                if l.startswith(("ATOM", "HETATM")):
                    atoms += 1; chains.add(l[21])
        row = dict(kind=r["kind"], pdb=r["pdb"], atoms=atoms, chains=len(chains))
        g_path = os.path.join(workdir, "gpu", r["png"])
        if not os.path.exists(g_path):
            row.update(psnr_db=None, note="no GPU image"); rows.append(row); continue
        pub = np.asarray(Image.open(os.path.join(workdir, r["png"])).convert("RGB"), float)
        g = np.asarray(Image.open(g_path).convert("RGB"), float)
        if pub.shape != g.shape:
            row.update(psnr_db=None, note=f"shape {pub.shape} vs {g.shape}"); rows.append(row); continue
        mse = ((pub - g) ** 2).mean()
        fp, fg = np.abs(pub - 255).sum(2) > 6, np.abs(g - 255).sum(2) > 6
        row.update(psnr_db=round(99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse)), 2),
                   fg_iou=round(float((fp & fg).sum() / max((fp | fg).sum(), 1)), 4),
                   mean_abs_diff=round(float(np.abs(pub - g).mean()), 3),
                   max_abs_diff=int(np.abs(pub - g).max()))
        rows.append(row)
    json.dump(rows, open(out_json, "w"), indent=0)
    p = [x["psnr_db"] for x in rows if x.get("psnr_db") is not None]
    print(f"compared {len(p)}/{len(rows)}; PSNR min {min(p):.1f} median {sorted(p)[len(p)//2]:.1f}" if p else "nothing compared")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "sample":
        sample(a[1], int(a[2]), int(a[3]), int(a[4]), a[5], a[6])
    elif a[0] == "fetch":
        fetch(a[1], int(a[2]), int(a[3]), a[5])
    elif a[0] == "cxc":
        cxc(a[1])
    elif a[0] == "compare":
        compare(a[1], a[2])
