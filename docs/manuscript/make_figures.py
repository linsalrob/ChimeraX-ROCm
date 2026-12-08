# SPDX-License-Identifier: MIT
"""Figures for docs/manuscript/manuscript.md.

  python3 make_figures.py [figure ...]      (default: all whose inputs exist)

Inputs are the small summary data files in docs/manuscript/data/ (CC0), produced from the raw
benchmark outputs by collect_data.py, plus example images given by environment variables
(images are not redistributed in the repository: PHROG_structures images are CC BY 4.0 and the
ChimeraX reference renders are ours). Outputs: figures/figN_*.pdf and .png (300 dpi).
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, FIG = os.path.join(HERE, "data"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
sns.set_theme(context="paper", style="whitegrid", font_scale=1.0)
PAL = sns.color_palette("colorblind")
CPU_C, GPU_C = PAL[0], PAL[1]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def load(name):
    import gzip
    p = os.path.join(DATA, name)
    if os.path.exists(p):
        return json.load(open(p))
    if os.path.exists(p + ".gz"):
        return json.load(gzip.open(p + ".gz", "rt"))
    return None


# ---------------------------------------------------------------------------------------------
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.set_xlim(0, 100); ax.set_ylim(-5, 58); ax.axis("off")

    def box(x, y, w, h, text, color, fs=6.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc=color, ec="0.3", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x0, y0, x1, y1, text=None, dx=0, dy=1.0, ha="center"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9, color="0.25"))
        if text:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, ha=ha, fontsize=6, color="0.25")

    host, gpu, lg = "#e8eef7", "#fbe9d9", "#f3e1ef"
    ax.text(0.5, 55.5, "ChimeraX process (CPU)", fontsize=8, weight="bold")
    box(1, 42, 21, 10, "Unmodified .cxc script\nopen, style, lighting,\nsave image.png", host)
    box(26.5, 42, 21, 10, "save_image and\nView.image_rgba\n(patched by rocm backend)", host)
    box(52, 42, 21, 10, "Scene reader (scene.py)\ndrawings, instances,\ncamera, lights, clip planes", host)
    box(77.5, 42, 21.5, 10, "Unsupported content?\n(textures, mesh style, ...)\nrefuse, or ChimeraX OpenGL", host)
    box(26.5, 28, 21, 9, "Shadow transforms\n(chimerax_shadows.py)", lg)
    box(77.5, 28, 21.5, 9, "Overlay compositing\n(labels, 2D overlays\ndrawn by ChimeraX)", host)
    box(52, 28, 21, 9, "PNG writer\n(synchronous, or\nbounded async queue)", host)
    arrow(22, 47, 26.5, 47); arrow(47.5, 47, 52, 47); arrow(73, 47, 77.5, 47)
    arrow(56, 42, 44, 37); arrow(77.5, 32.5, 73, 32.5)
    ax.text(0.5, -2.5, "libchxhip.so on one MI250X GCD (HIP compute kernels; no graphics queue)", fontsize=8, weight="bold")
    stages = [("expand\ninstances", gpu), ("shadow and\nmultishadow\nmaps", gpu), ("transform,\nnear-clip,\nrasterise to\nvisibility buffer", gpu),
              ("shade\n(ChimeraX\nlighting)", lg), ("silhouettes,\ntransparency\nblend", lg), ("resolve\nsupersamples\nto RGBA8", gpu)]
    x = 1
    for i, (t, c) in enumerate(stages):
        box(x, 2, 13.5, 15, t, c, fs=6.5)
        if i:
            arrow(x - 3, 9.5, x, 9.5)
        x += 16.6
    arrow(37, 28, 37, 17.3, "meshes + parameters\n(geometry cached on GPU)", dx=1.5, dy=-0.5, ha="left")
    arrow(88, 17.3, 88, 28, "RGBA", dx=1.5, dy=-0.5, ha="left")
    ax.add_patch(FancyBboxPatch((62, 54.7), 1.6, 1.6, boxstyle="square,pad=0", fc=lg, ec="0.3", lw=0.6))
    ax.text(64.5, 55.5, "derived from ChimeraX (LGPL-2.1-only)", fontsize=6, va="center")
    save(fig, "fig1_architecture")


# ---------------------------------------------------------------------------------------------
def fig2_images():
    """CPU (ChimeraX OpenGL/llvmpipe) vs GPU vs amplified difference, for example cases.
    FIG2_CASES: semicolon-separated 'label|cpu.png|gpu.png' triples."""
    from PIL import Image
    spec = os.environ.get("FIG2_CASES")
    if not spec:
        print("fig2: set FIG2_CASES"); return
    cases = [c.split("|") for c in spec.split(";") if c]
    fig, axes = plt.subplots(len(cases), 3, figsize=(6.6, 2.2 * len(cases)))
    axes = np.atleast_2d(axes)
    for r, (label, a, b) in enumerate(cases):
        x = np.asarray(Image.open(a).convert("RGB"), float); y = np.asarray(Image.open(b).convert("RGB"), float)
        mse = ((x - y) ** 2).mean(); psnr = 99 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
        d = np.abs(x - y).max(axis=2)
        axes[r, 0].imshow(x.astype(np.uint8)); axes[r, 1].imshow(y.astype(np.uint8))
        im = axes[r, 2].imshow(d, cmap="magma", norm=matplotlib.colors.PowerNorm(0.4, vmin=0, vmax=32))
        axes[r, 0].set_ylabel(label, fontsize=8)
        axes[r, 2].set_title(f"PSNR {psnr:.1f} dB, max |Δ| {int(d.max())}", fontsize=7)
        for c in range(3):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([]); axes[r, c].grid(False)
    axes[0, 0].set_title("ChimeraX OpenGL (CPU)", fontsize=8); axes[0, 1].set_title("ChimeraX-ROCm (GPU)", fontsize=8)
    if len(cases) > 1:
        axes[0, 2].set_title("|difference| (0–32 of 255, gamma 0.4)\n" + axes[0, 2].get_title(), fontsize=7)
    cb = fig.colorbar(im, ax=axes[:, 2], shrink=0.6, pad=0.02); cb.set_label("max channel |Δ|", fontsize=7)
    save(fig, "fig2_images")


# ---------------------------------------------------------------------------------------------
def fig3_fidelity():
    d = load("fidelity_all.json")
    if not d:
        print("fig3: no data"); return
    import pandas as pd
    df = pd.DataFrame(d["rows"]).dropna(subset=["psnr_db"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1, 1.25]))
    KC = {"monomer": PAL[2], "oligomer": PAL[4]}
    sns.histplot(df, x="psnr_db", hue="kind", hue_order=["monomer", "oligomer"], bins=60, element="step", stat="count",
                 common_norm=False, ax=axes[0], palette=KC)
    axes[0].get_legend().set_title(None)
    axes[0].set_xlabel("PSNR against published image (dB)"); axes[0].set_ylabel("structures")
    for kind, c in KC.items():
        s = df[df.kind == kind]
        axes[1].scatter(s.atoms, s.psnr_db, s=1.5, alpha=0.25, color=c, label=f"{kind} (n={len(s):,})", rasterized=True)
    axes[1].set_xscale("log"); axes[1].set_xlabel("atoms"); axes[1].set_ylabel("PSNR (dB)")
    axes[1].legend(fontsize=7, markerscale=6, loc="lower left")
    save(fig, "fig3_fidelity")


# ---------------------------------------------------------------------------------------------
def fig4_speedup():
    p = load("period3.json")
    if not p or "cpu" not in p["stratified"]:
        print("fig4: no period-3 data"); return
    import pandas as pd
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    cpu = {r["pdb"]: r for r in p["stratified"]["cpu"]}; gpu = {r["pdb"]: r for r in p["stratified"]["gpu"]}
    rows = [dict(atoms=cpu[k]["atoms"], lighting="full/soft (ambient occlusion)" if "multishadow" in cpu[k]["lighting"] else "default",
                 speedup=cpu[k]["total_s"] / gpu[k]["total_s"]) for k in cpu if k in gpu]
    df = pd.DataFrame(rows)
    sns.scatterplot(df, x="atoms", y="speedup", hue="lighting", s=10, alpha=0.7, ax=axes[0], palette=[CPU_C, GPU_C], edgecolor="none")
    axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].axhline(1, color="0.4", lw=0.8)
    axes[0].set_ylabel("speed-up per structure, open + setup + save\n(CPU / GPU; medians over runs)"); axes[0].legend(fontsize=6.5, title=None)
    axes[0].set_title("400 PHROG structures, 512 px, supersample 3", fontsize=8)
    fig.subplots_adjust(wspace=0.4)
    if p["resolution"]:
        r = pd.DataFrame(p["resolution"])
        r["rep"] = r["run"].str.extract(r"_(\d+)$")[0]
        piv = r.pivot_table(index=["structure", "lighting", "width", "rep"], columns="mode", values="save_s").reset_index().dropna()
        piv["speedup"] = piv["cpu"] / piv["gpu"]
        piv["case"] = piv["structure"].str.replace(".pdb.gz", "").str.replace(".pdb", "") + ", " + piv["lighting"]
        sns.lineplot(piv, x="width", y="speedup", hue="case", marker="o", ax=axes[1], palette="colorblind",
                     estimator="median", errorbar=("pi", 100))
        axes[1].set_xscale("log", base=2); axes[1].set_yscale("log")
        axes[1].set_xlabel("image width (px), supersample 3"); axes[1].set_ylabel("save-only speed-up (CPU / GPU)")
        axes[1].legend(fontsize=6, title=None)
    save(fig, "fig4_speedup")


# ---------------------------------------------------------------------------------------------
def fig5_throughput():
    p = load("period3.json")
    if not p or not p["pack"]:
        print("fig5: no period-3 data"); return
    import pandas as pd
    df = pd.DataFrame(p["pack"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    sns.pointplot(df, x="processes", y="images_per_s", ax=axes[0], errorbar=("pi", 100), estimator="median",
                  color=GPU_C, markersize=4, linewidth=1)
    axes[0].set_xlabel("ChimeraX processes per GCD"); axes[0].set_ylabel("images per second (400 PHROG)")
    axes[0].set_ylim(0, None)
    c = pd.DataFrame(p.get("cost", []))
    if len(c):
        c["hw"] = ["CPU" if x.startswith("CPU") else "GPU" for x in c.config]
        sns.barplot(c, y="config", x="su_per_1000_images", hue="hw", palette={"CPU": CPU_C, "GPU": GPU_C}, ax=axes[1],
                    errorbar=None, legend=False, dodge=False)
        axes[1].set_xlabel("SU per 1,000 images (Pawsey rates)"); axes[1].set_ylabel("")
        for i, v in enumerate(c.su_per_1000_images):
            axes[1].text(v + 0.1, i, f"{v:.2f}", va="center", fontsize=7)
        axes[1].set_xlim(0, c.su_per_1000_images.max() * 1.2)
        fig.subplots_adjust(wspace=0.85)
    save(fig, "fig5_throughput")


# ---------------------------------------------------------------------------------------------
def fig6_movie():
    p = load("period3.json")
    if not p or not p["movie"]:
        print("fig6: no period-3 data"); return
    import pandas as pd
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for i, run in enumerate(p["movie"]):
        fr = run["gpu_frames"]
        axes[0].plot(range(1, len(fr) + 1), [f["gpu_ms"] for f in fr], "o-", ms=2, color=GPU_C, alpha=0.8,
                     label="GPU time" if i == 0 else None)
        axes[0].plot(range(1, len(fr) + 1), [f["shadow_ms"] for f in fr], "s-", ms=1.5, color=PAL[2], alpha=0.8,
                     label="of which shadow maps" if i == 0 else None)
    axes[0].set_yscale("log"); axes[0].set_xlabel("frame"); axes[0].set_ylabel("ms per frame"); axes[0].legend(fontsize=7)
    axes[0].set_title(f"{len(p['movie'])} runs; caches reused from frame 2", fontsize=8)
    rows = []
    for run in p["movie"]:
        for mode in ("opengl", "gpu"):
            for k in ("record_s", "encode_s"):
                if k in run[mode]:
                    rows.append(dict(mode={"opengl": "ChimeraX OpenGL (CPU)", "gpu": "ChimeraX-ROCm"}[mode], stage=k[:-2], s=run[mode][k]))
    sns.barplot(pd.DataFrame(rows), x="stage", y="s", hue="mode", ax=axes[1], palette=[CPU_C, GPU_C], errorbar=("pi", 100),
                estimator="median")
    axes[1].set_yscale("log"); axes[1].set_ylabel("seconds, 36 frames"); axes[1].set_xlabel("")
    fig.subplots_adjust(wspace=0.4)
    axes[1].legend(fontsize=6.5, title=None)
    save(fig, "fig6_movie")


# ---------------------------------------------------------------------------------------------
def fig7_variability():
    v = load("variability.json"); p = load("period3.json")
    if not v:
        print("fig7: no data"); return
    import pandas as pd
    from datetime import datetime
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ref = pd.DataFrame(v["cpu_reference"]).dropna(subset=["start"]).drop_duplicates(subset=["job", "cpu_reference_s"])
    ref = ref.assign(t=pd.to_datetime(ref.start), source="test jobs, 8 Dec")
    if p and p.get("cpu_reference"):
        r3 = pd.DataFrame(p["cpu_reference"]); ref = pd.concat([ref, r3.assign(t=pd.to_datetime(r3.start), source="benchmark nodes, 9 Dec")])
    t0 = pd.Timestamp("2026-12-08T00:00:00")
    ref["hours"] = (ref.t - t0).dt.total_seconds() / 3600
    sns.scatterplot(ref, x="hours", y="cpu_reference_s", hue="source", ax=axes[0], s=16, palette=[PAL[3], PAL[2]], zorder=3)
    axes[0].set_xlabel("job start (hours from 00:00 AWST, 8 Dec 2026)"); axes[0].set_ylabel("fixed CPU workload (s)")
    axes[0].set_ylim(0, None); axes[0].legend(fontsize=6.5, title=None, loc="lower right")
    axes[0].axvspan(16, 19, color="0.9", zorder=0)
    df = pd.DataFrame(v["runs"])[["mode", "period", "wall_s"]]
    df["period"] = df["period"].map({"before 16:00": "8 Dec,\nbefore 16:00", "after 16:00": "8 Dec,\n16:00-19:00"})
    if p:
        df = pd.concat([df, pd.DataFrame([dict(mode=r["mode"], period="9 Dec", wall_s=r["wall_s"]) for r in p["runs"]])])
    df["mode"] = df["mode"].str.upper()
    sns.stripplot(df, x="period", y="wall_s", hue="mode", ax=axes[1], size=4, jitter=0.15, palette={"CPU": CPU_C, "GPU": GPU_C},
                  order=["8 Dec,\nbefore 16:00", "8 Dec,\n16:00-19:00", "9 Dec"])
    axes[1].set_yscale("log"); axes[1].set_ylabel("400 structures, job wall time (s)"); axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", labelsize=6.5); axes[1].legend(fontsize=6.5, title=None)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "fig7_variability")


FIGS = dict(fig1=fig1_architecture, fig2=fig2_images, fig3=fig3_fidelity, fig4=fig4_speedup,
            fig5=fig5_throughput, fig6=fig6_movie, fig7=fig7_variability)
if __name__ == "__main__":
    for k in (sys.argv[1:] or FIGS):
        FIGS[k]()
