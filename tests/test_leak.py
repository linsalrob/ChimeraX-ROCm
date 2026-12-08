# SPDX-License-Identifier: MIT
"""Long-running host/GPU memory and resource-leak test.

  chimerax --offscreen --exit --script "test_leak.py DATA_DIR OUT_DIR MODE CYCLES"

MODE  full     varied scenes through the GPU backend: structures of different sizes, styles,
               lighting (default/simple/soft/full), transparency, clip planes, labels (compositing),
               image sizes 200-1600 px, supersample 1-4, movie-style frames reusing cached geometry,
               and asynchronous saving in every fifth cycle
      matched  simple-lighting scenes through the GPU backend
      control  the same simple-lighting scenes through ChimeraX's own OpenGL (no backend), to
               separate ChimeraX's own host-memory growth from the backend's
      fullcontrol  the "full" scene sequence through ChimeraX's own OpenGL (no backend)
  LEAK_SMALL=1 forces 200-px images at supersample 1 (to keep the OpenGL control affordable)

Every 20 cycles records host RSS, GPU memory in use (hipMemGetInfo), open file descriptors
and threads. Pass criteria (gpu modes): GPU memory in use at the end is within 64 MB of its
level after warm-up (first quarter), open files and threads do not grow, and the host RSS
slope over the second half is reported (judged against the control run, not here).
Writes OUT_DIR/leak_MODE.json; exits 1 on failure.
"""
import ctypes, gc, glob, json, os, random, sys, time
import numpy as np
from chimerax.core.commands import run

data, out, mode, cycles = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(out, exist_ok=True)
rng = random.Random(59)

_hip = None
def gpu_used_mb():
    global _hip
    if _hip is None:
        for line in open("/proc/self/maps"):
            if "libamdhip64.so" in line:
                _hip = ctypes.CDLL(line.split()[-1]); break
        else:
            return None
    f, t = ctypes.c_size_t(), ctypes.c_size_t()
    if _hip.hipMemGetInfo(ctypes.byref(f), ctypes.byref(t)) != 0:
        return None
    return (t.value - f.value) / 2**20

def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024

structs = [f"{data}/1ubq.pdb", f"{data}/1D3Z.pdb"] + sorted(glob.glob(f"{data}/phrog/pdb/*.pdb.gz"))
big = f"{data}/4v6x.cif"
if mode in ("full", "matched"):
    run(session, "rocm backend on fallback false")
samples, t0, renders = [], time.time(), 0
for c in range(cycles):
    full = mode in ("full", "fullcontrol")
    if full and c % 100 == 99 and os.path.exists(big):
        run(session, f"open {big}; cartoon; hide atoms; lighting soft; view")
    else:
        run(session, f"open {rng.choice(structs)}; view")
        if full:
            run(session, rng.choice(["cartoon", "show atoms; style stick", "show atoms; style sphere",
                                     "surface", "surface; transparency 50 surfaces"]))
            run(session, "lighting " + rng.choice(["default", "simple", "soft", "full"]))
            if rng.random() < 0.2:
                run(session, "clip near -2 position #1")
            if rng.random() < 0.15:
                run(session, "2dlabels text 'leak test' xpos 0.1 ypos 0.9 size 20")
            run(session, "graphics silhouettes " + rng.choice(["true", "false"]))
        else:
            run(session, rng.choice(["cartoon", "show atoms; style stick"]) + "; lighting simple")
    if mode == "full" and c % 5 == 4:
        run(session, "rocm backend on fallback false asyncSave true")
    w = rng.choice([200, 400, 800, 1200, 1600]) if full else rng.choice([200, 400])
    ss = rng.choice([1, 2, 3, 4]) if full else 3
    frames = rng.choice([1, 1, 1, 4]) if full else 1
    if os.environ.get("LEAK_SMALL") == "1":
        w, ss = 200, 1
    for k in range(frames):                       # movie-style: same scene, new camera
        run(session, f"save {out}/img_{mode}.png width {w} supersample {ss}")
        renders += 1
        if frames > 1:
            run(session, "turn y 10")
    if mode == "full" and c % 5 == 4:
        run(session, "rocm wait; rocm backend on fallback false asyncSave false")
    run(session, "close all; 2dlabels delete; clip off; lighting default")
    if c % 20 == 19 or c == cycles - 1:
        gc.collect()
        s = dict(cycle=c + 1, renders=renders, t=round(time.time() - t0, 1), rss_mb=round(rss_mb(), 1),
                 gpu_mb=None if "control" in mode else round(gpu_used_mb() or -1, 1),
                 fds=len(os.listdir("/proc/self/fd")), threads=len(os.listdir("/proc/self/task")))
        samples.append(s); print(json.dumps(s), flush=True)

def slope(key, part):
    xs = np.array([s["renders"] for s in part], float); ys = np.array([s[key] for s in part], float)
    return float(np.polyfit(xs, ys, 1)[0] * 1000) if len(part) > 2 else None
half = samples[len(samples) // 2:]
q1 = samples[max(len(samples) // 4 - 1, 0)]
res = dict(mode=mode, cycles=cycles, renders=renders, seconds=round(time.time() - t0, 1), samples=samples,
           rss_slope_mb_per_1000_renders_second_half=slope("rss_mb", half),
           rss_first=samples[0]["rss_mb"], rss_last=samples[-1]["rss_mb"],
           fds_first=samples[0]["fds"], fds_last=samples[-1]["fds"], fds_max=max(s["fds"] for s in samples),
           threads_first=samples[0]["threads"], threads_last=samples[-1]["threads"])
ok = True
if "control" not in mode:
    res.update(gpu_after_warmup_mb=q1["gpu_mb"], gpu_last_mb=samples[-1]["gpu_mb"], gpu_max_mb=max(s["gpu_mb"] for s in samples),
               gpu_slope_mb_per_1000_renders_second_half=slope("gpu_mb", half))
    ok = samples[-1]["gpu_mb"] <= q1["gpu_mb"] + 64 and res["fds_last"] <= res["fds_first"] + 4 \
        and res["threads_last"] <= res["threads_first"] + 4
res["passed"] = bool(ok)
json.dump(res, open(f"{out}/leak_{mode}.json", "w"), indent=1)
print(f"LEAK {mode} {'PASSED' if ok else 'FAILED'}: {json.dumps({k: v for k, v in res.items() if k != 'samples'})}", flush=True)
if not ok:
    os._exit(1)
