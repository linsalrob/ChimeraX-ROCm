# SPDX-License-Identifier: MIT
"""Collect raw benchmark outputs into the summary data files used by make_figures.py.

  python3 collect_data.py RAW_DIR

RAW_DIR is the development area holding the job outputs (batch10k/, studies/, phrog_dataset/).
Writes data/*.json (CC0). Rates: Pawsey published service units, 1 SU per CPU core-hour and
64 SU per GCD-hour (to be confirmed with Pawsey).
"""
import glob, gzip, json, os, re, statistics as st, sys

RAW = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data"); os.makedirs(OUT, exist_ok=True)
CPU_SU_H, GPU_SU_H = 8.0, 64.0          # 8-core CPU job; one GCD


def dump(name, obj, gz=False):
    p = os.path.join(OUT, name + (".gz" if gz else ""))
    if gz:
        with gzip.open(p, "wt") as f:
            json.dump(obj, f, separators=(",", ":"))
    else:
        json.dump(obj, open(p, "w"), indent=1)
    print("wrote", p)


def probe(log):
    """PROBE lines and the mean clock from a job log."""
    txt = open(log).read()
    m = re.findall(r"PROBE (\w+) host=(\S+) sha256_512MB_s=([\d.]+)", txt)
    mhz = re.search(r"MHZ_MEAN_DURING_RUN ([\d.]+)", txt)
    return dict(host=m[0][1] if m else None, sha_start_s=float(m[0][2]) if m else None,
                sha_end_s=float(m[-1][2]) if len(m) > 1 else None, mhz_mean=float(mhz.group(1)) if mhz else None)


# --- fidelity: complete PHROG_structures set -------------------------------------------------
rows = []
for f in sorted(glob.glob(f"{RAW}/batch10k/all/chunk_*.json")):
    rows += json.load(open(f))
logs = sorted(glob.glob(f"{RAW}/batch10k/batch_54347334_*.log"))
fallbacks = sum(int(m) for l in logs for m in re.findall(r"fallbacks=(\d+)", open(l).read()))
errors = sum(int(m) for l in logs for m in re.findall(r"errors=(\d+)", open(l).read()))
fetched = sum(int(m) for l in logs for m in re.findall(r": (\d+) fetched and verified", open(l).read()))
failed = sum(int(m) for l in logs for m in re.findall(r"verified, (\d+) failed", open(l).read()))
render_s = sum(int(m) for l in logs for m in re.findall(r"RENDER (\d+)s", open(l).read()))
ok = [r for r in rows if r.get("psnr_db") is not None]
summ = dict(structures=len(rows), compared=len(ok), fetched=fetched, fetch_failed=failed, fallbacks=fallbacks,
            errors=errors, chunks=len(logs), render_s_sum=render_s)
for kind in ("monomer", "oligomer", "all"):
    p = sorted(r["psnr_db"] for r in ok if kind == "all" or r["kind"] == kind)
    iou = [r["fg_iou"] for r in ok if kind == "all" or r["kind"] == kind]
    if p:
        summ[kind] = dict(n=len(p), psnr_min=p[0], psnr_p01=p[int(0.001 * len(p))], psnr_p5=p[int(0.05 * len(p))],
                          psnr_median=p[len(p) // 2], psnr_max=p[-1], below_50=sum(x < 50 for x in p),
                          below_40=sum(x < 40 for x in p), fg_iou_min=min(iou))
summ["lowest"] = sorted(ok, key=lambda r: r["psnr_db"])[:10]
dump("fidelity_all.json", dict(summary=summ, rows=[{k: r.get(k) for k in ("kind", "pdb", "atoms", "chains", "psnr_db", "fg_iou",
                                                                          "max_abs_diff")} for r in rows]), gz=True)
dump("fidelity_summary.json", summ)

# --- stratified: per-structure medians over the repeated runs (all after the ~16:00 CPU change) ----
REP = dict(cpu=[54347290, 54347292, 54347294, 54347296, 54347298],
           gpu=[54347291, 54347293, 54347295, 54347297, 54347299, 54347423, 54347424, 54347425, 54347426, 54347427,
                54347428, 54347429])
strat = {}
for mode, ids in REP.items():
    per = {}
    for i in ids:
        f = f"{RAW}/studies/strat_{mode}_{i}/stratified_{mode}.json"
        if os.path.exists(f):
            for r in json.load(open(f))["rows"]:
                per.setdefault(r["pdb"], dict(r, runs=[]))["runs"].append(r["total_s"])
    strat[mode] = [dict({k: v for k, v in r.items() if k not in ("runs", "total_s")}, total_s=st.median(r["runs"]),
                        n_runs=len(r["runs"])) for r in per.values()]
strat["note"] = "total_s = median over repeated runs of open + setup + save per structure"
strat["first_runs"] = dict(cpu=json.load(open(f"{RAW}/studies/strat_cpu_54340127/stratified_cpu.json"))["rows"],
                           gpu=json.load(open(f"{RAW}/studies/strat_gpu_54340128/stratified_gpu.json"))["rows"])
dump("stratified.json", strat)

# --- variability: every 400-structure run ----------------------------------------------------
runs = []
for mode in ("cpu", "gpu"):
    for d in sorted(glob.glob(f"{RAW}/studies/strat_{mode}_*/")):
        jid = d.rstrip("/").split("_")[-1]
        js = glob.glob(d + f"stratified_{mode}.json"); log = f"{RAW}/studies/strat_{mode}_{jid}.log"
        if not js or not os.path.exists(log):
            continue
        txt = open(log).read(); w = re.search(r"PROCESS_WALL ([\d.]+)", txt)
        if not w:
            continue
        R = json.load(open(js[0]))["rows"]
        pr = probe(log)
        runs.append(dict(mode=mode, job=jid, wall_s=float(w.group(1)), per_structure_sum_s=sum(r["total_s"] for r in R),
                         median_save_ms=st.median(r["save_s"] for r in R) * 1000,
                         median_encode_ms=(st.median(r["encode_s"] for r in R if r.get("encode_s")) * 1000) if mode == "gpu" else None,
                         median_open_ms=st.median(r["open_s"] for r in R) * 1000, **pr,
                         node_state="probed" if pr["sha_start_s"] else "not probed"))
import subprocess
def start_time(jid):
    try:
        out = subprocess.run(["sacct", "-j", str(jid), "-X", "-n", "-P", "--format=Start,NodeList"], capture_output=True,
                             text=True, timeout=60,
                             env=dict(os.environ, SLURM_TIME_FORMAT="%Y-%m-%dT%H:%M:%S")).stdout.strip().split("|")
        return out[0], out[1]
    except Exception:
        return None, None
for r in runs:
    r["start"], r["node"] = start_time(r["job"])
    r["period"] = "before 16:00" if r["start"] and r["start"][11:16] < "16:00" else "after 16:00"
ref = []                                   # fixed CPU work: test_kernel.py float64 ray caster
for f in glob.glob(f"{RAW}/ChimeraX-ROCm/tests/out_*/kernel/report.json") + glob.glob(f"{RAW}/studies/split_*/kernel_*/report.json"):
    jid = re.findall(r"(\d{8})", f)[0]
    t, node = start_time(jid)
    ref.append(dict(job=jid, start=t, node=node, cpu_reference_s=json.load(open(f))["validation"]["cpu_reference_seconds"]))
dump("variability.json", dict(runs=runs, cpu_reference=sorted(ref, key=lambda r: r["start"] or "")))

# --- packing ---------------------------------------------------------------------------------
prow = []
for log in sorted(glob.glob(f"{RAW}/studies/pack_*.log")):
    txt = open(log).read(); jid = re.search(r"pack_(\d+)", log).group(1)
    pr = probe(log)
    for n, wall, ips in re.findall(r"N=(\d+) wall=(\d+)s images=400 fallbacks=0 images_per_s=([\d.]+)", txt):
        t, node = start_time(jid)
        prow.append(dict(job=jid, processes=int(n), wall_s=int(wall), images_per_s=float(ips), **pr, start=t,
                         condition="before 16:00" if t and t[11:16] < "16:00" else "after 16:00"))
cost = []
if prow:
    for n in (1, 2, 4, 8):
        ips = [r["images_per_s"] for r in prow if r["processes"] == n and r["condition"] == "after 16:00"]
        if ips:
            cost.append(dict(config=f"GPU, {n}/GCD", su_per_1000_images=1000 * GPU_SU_H / 3600 / st.median(ips),
                             images_per_s_median=st.median(ips)))
cpu_runs = [r for r in runs if r["mode"] == "cpu" and r.get("period") == "after 16:00"]
if cpu_runs:
    walls = sorted(r["wall_s"] for r in cpu_runs)
    cost.append(dict(config="CPU, 8 cores", su_per_1000_images=1000 * CPU_SU_H * st.median(walls) / 3600 / 400,
                     images_per_s_median=400 / st.median(walls)))
dump("packing.json", dict(rows=prow, cost=cost, rates=dict(cpu_su_per_core_hour=1, gpu_su_per_gcd_hour=64)))

# --- resolution ------------------------------------------------------------------------------
rr = []
for f in glob.glob(f"{RAW}/studies/res_*_*.json"):
    rr += json.load(open(f))
if rr:
    dump("resolution.json", dict(rows=rr))

# --- movie -----------------------------------------------------------------------------------
mv = []
for f in sorted(glob.glob(f"{RAW}/studies/movie_*/movie.json")):
    m = json.load(open(f)); m["job"] = f.split("movie_")[1].split("/")[0]; mv.append(m)
if mv:
    dump("movie.json", dict(runs=mv))

# --- leak --------------------------------------------------------------------------------------
LEAK = {"54347368": "pilot (found the async-writer thread leak; fixed afterwards)",
        "54355637": "2,000 varied cycles, GPU backend, plus simple-scene matched and OpenGL control",
        "54357158": "400 varied cycles at 200 px, GPU backend",
        "54357159": "the same 400 varied cycles at 200 px, ChimeraX OpenGL control"}
lk = []
for f in sorted(glob.glob(f"{RAW}/studies/leak*_*/leak_*.json")):
    jid = re.search(r"leak2?_(\d+)/", f).group(1)
    d = json.load(open(f)); d.update(job=jid, description=LEAK.get(jid, "")); lk.append(d)
if lk:
    dump("leak.json", dict(runs=lk))

# --- HIP RT concurrent first use (8 processes, empty shared cache) ---------------------------
hc = []
for log in sorted(glob.glob(f"{RAW}/studies/hiprt_conc_*.log")):
    txt = open(log).read(); jid = re.search(r"hiprt_conc_(\d+)", log).group(1)
    im = re.search(r"images (\d+) identical_to_first (\d+)", txt)
    cold = re.search(r"ROUND cold wall=(\d+)s cache_files=(\d+)", txt)
    if jid == "54347369":          # 0.2.0rc1: the HIP RT kernel did not compile at all (fixed in 0.3.0rc1)
        continue
    # 54355650 ran before the lock existed; 54356767 and 54356864-66 disabled it (CHIMERAX_ROCM_HIPRT_NO_LOCK=1)
    hc.append(dict(job=jid, lock=jid in ("54356768", "54356769"),
                   cold_wall_s=int(cold.group(1)) if cold else None, cache_files=int(cold.group(2)) if cold else None,
                   images=int(im.group(1)) if im else None, identical=int(im.group(2)) if im else None,
                   aborts=len(re.findall(r"std::length_error", " ".join(open(p).read() for p in glob.glob(f"{RAW}/studies/hiprt_conc_{jid}/*.log")))),
                   module_load_failures=sum(open(p).read().count("oroModuleLoadData failed") for p in glob.glob(f"{RAW}/studies/hiprt_conc_{jid}/*.log"))))
if hc:
    dump("hiprt_concurrency.json", dict(note="cold round: 8 processes, empty shared kernel cache; warm round: 8 more. "
                                             "images = PNGs written (of 16); identical = equal to the first image", runs=hc))

# --- period 3 (9 Dec 2026, after the slowdown had ended): repeated runs on distinct nodes, 0.3.0b1 -----
P3 = f"{RAW}/studies/p3"
p3 = dict(note="9 Dec 2026; each set ran as one multi-node job, one run per node, all nodes distinct; 0.3.0b1 "
               "installed from the public snapshot", runs=[], stratified={}, movie=[], resolution=[], pack=[])
for d in sorted(glob.glob(f"{P3}/strat_*_*_*/")):
    mode = "cpu" if "/strat_cpu_" in d else "gpu"
    txt = open(d + "run.log").read(); w = re.search(r"PROCESS_WALL ([\d.]+)", txt)
    js = glob.glob(d + f"stratified_{mode}.json")
    if not (w and js):
        continue
    R = json.load(open(js[0]))["rows"]
    host = re.search(r"host=(\S+)", txt).group(1); ref = re.search(r"cpu_reference_seconds': ([\d.]+)", txt)
    sha = re.findall(r"sha256_512MB_s=([\d.]+)", txt)
    p3["runs"].append(dict(mode=mode, run=d.rstrip("/").split("_", 2)[-1], node=host, wall_s=float(w.group(1)),
                           per_structure_sum_s=sum(r["total_s"] for r in R), cpu_reference_s=float(ref.group(1)) if ref else None,
                           sha256_probe_s=[float(x) for x in sha]))
    for r in R:
        p3["stratified"].setdefault(mode, {}).setdefault(r["pdb"], dict({k: v for k, v in r.items() if k.endswith("_s") is False}, runs={}))
        for k, v in r.items():
            if k.endswith("_s") and isinstance(v, (int, float)):
                p3["stratified"][mode][r["pdb"]]["runs"].setdefault(k, []).append(v)
for mode, per in p3["stratified"].items():         # medians over runs for every timing field
    p3["stratified"][mode] = [dict({k: v for k, v in r.items() if k != "runs"}, n_runs=len(r["runs"].get("total_s", [])),
                                   **{k: st.median(v) for k, v in r["runs"].items()}) for r in per.values()]
for f in sorted(glob.glob(f"{P3}/movie_gpu_*/movie.json")):
    m = json.load(open(f)); txt = open(os.path.dirname(f) + "/run.log").read()
    m.update(run=f.split("movie_gpu_")[1].split("/")[0], node=re.search(r"host=(\S+)", txt).group(1)); p3["movie"].append(m)
for f in sorted(glob.glob(f"{P3}/res_*_*/res.json")):
    txt = open(os.path.dirname(f) + "/run.log").read(); node = re.search(r"host=(\S+)", txt).group(1)
    p3["resolution"] += [dict(r, run=f.split("/")[-2], node=node) for r in json.load(open(f))]
for log in sorted(glob.glob(f"{P3}/pack_*.log")):
    txt = open(log).read(); jid = re.search(r"pack_(\d+)", log).group(1); host = re.search(r"host=(\S+)", txt)
    for n, wall, ips in re.findall(r"N=(\d+) wall=(\d+)s images=400 fallbacks=0 images_per_s=([\d.]+)", txt):
        p3["pack"].append(dict(job=jid, node=host.group(1) if host else None, processes=int(n), wall_s=int(wall), images_per_s=float(ips)))
p3["cpu_reference"] = []                     # fixed CPU workload measured at the end of each GPU task, and probe jobs
for log in sorted(glob.glob(f"{P3}/*_gpu_*/run.log")):
    txt = open(log).read(); ref = re.search(r"cpu_reference_seconds': ([\d.]+)", txt)
    if ref:
        p3["cpu_reference"].append(dict(task=log.split("/")[-2], node=re.search(r"host=(\S+)", txt).group(1),
                                        start=re.search(r"start=(\S+)", txt).group(1)[:19], cpu_reference_s=float(ref.group(1))))
for log in sorted(glob.glob(f"{RAW}/studies/cpu_probe/probe_*.log")):
    txt = open(log).read(); ref = re.search(r"cpu_reference_seconds': ([\d.]+)", txt)
    if ref:
        m = re.search(r"host=(\S+) (\S+)", txt)
        p3["cpu_reference"].append(dict(task="probe_" + re.search(r"probe_(\d+)", log).group(1), node=m.group(1),
                                        start=m.group(2)[:19], cpu_reference_s=float(ref.group(1))))
if p3["runs"]:
    cpu_w = [r["wall_s"] for r in p3["runs"] if r["mode"] == "cpu"]
    p3["cost"] = [dict(config="CPU, 8 cores (one process)", su_per_1000_images=1000 * CPU_SU_H * st.median(cpu_w) / 3600 / 400)] if cpu_w else []
    for n in (1, 2, 4, 8):
        ips = [r["images_per_s"] for r in p3["pack"] if r["processes"] == n]
        if ips:
            p3["cost"].append(dict(config=f"GPU, {n} process{'es' if n > 1 else ''} per GCD", su_per_1000_images=1000 * GPU_SU_H / 3600 / st.median(ips),
                                   images_per_s_median=st.median(ips), images_per_s_range=[min(ips), max(ips)], n_runs=len(ips)))
    dump("period3.json", p3)

# --- billed allocation of the complete-dataset array (frozen here: Slurm accounting expires) ---
BATCH = dict(job="54347334", elements=92, render_s_sum=render_s)
try:
    import subprocess
    out = subprocess.run(["sacct", "-j", "54347334", "-X", "-n", "-P", "--format=ElapsedRaw"], capture_output=True, text=True,
                         timeout=60).stdout.split()
    BATCH["allocated_gcd_s"] = sum(int(x) for x in out if x.isdigit())
except Exception:
    pass
if BATCH.get("allocated_gcd_s"):
    BATCH["allocated_su"] = BATCH["allocated_gcd_s"] / 3600 * GPU_SU_H
    dump("batch_cost.json", BATCH)
