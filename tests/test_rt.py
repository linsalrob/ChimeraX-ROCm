# SPDX-License-Identifier: MIT
"""Optional HIP RT renderer (`rocm save ... method rt`) against ChimeraX's OpenGL.

  HIPRT_PATH=... CHIMERAX_ROCM_HIPRT_LIBRARY=... chimerax --offscreen --exit --script "test_rt.py PDB OUT_DIR"

Ray-traced shadows differ from shadow maps by design, so the threshold is lower than for the
rasteriser (35 dB; measured 36.2 dB for surface_soft, 44.6 for cartoon_full in 0.3.0rc1 and 0.3.0b2). Writes OUT_DIR/report.json; exits 1 on failure.
"""
import json, os, sys
import numpy as np
from PIL import Image
from chimerax.core.commands import run

pdb, out = sys.argv[1], sys.argv[2]
start_cwd = os.getcwd()
os.makedirs(out, exist_ok=True)
rows = []
for name, setup in [("surface_soft", "surface; lighting soft"), ("cartoon_full", "cartoon; lighting full"),
                    ("sticks_simple_depthcue", "show atoms; style stick; cartoon hide; lighting simple")]:
    run(session, f"close; open {pdb}; set bgColor white; {setup}; view")
    run(session, f"save {out}/{name}_gl.png width 400 height 300 supersample 3")
    r = dict(case=name)
    try:
        run(session, f"rocm save {out}/{name}_rt.png width 400 height 300 supersample 3 method rt")
        a = np.asarray(Image.open(f"{out}/{name}_gl.png").convert("RGB"), float)
        b = np.asarray(Image.open(f"{out}/{name}_rt.png").convert("RGB"), float)
        mse = ((a - b) ** 2).mean()
        r["psnr_db"] = round(99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse)), 2)
        r["ok"] = r["psnr_db"] >= 35
    except Exception as e:
        r.update(ok=False, error=str(e)[:300])
    rows.append(r); print(json.dumps(r), flush=True)
# Orthographic with full-pixel sampling is supported: the coverage check must use the same sampling
# (thin sticks cover different samples with ChimeraX's half-pixel spread) and accept the image.
r = dict(case="ortho_full_sampling_accepted")
target = f"{out}/ortho_full_rt.png"
try:
    run(session, f"close; open {pdb}; set bgColor white; show atoms; style stick; cartoon hide; camera ortho; view")
    run(session, f"rocm save {target} width 400 height 300 supersample 3 method rt orthoSampling full")
    cov = session._rocm_last_stats["coverage_check"]
    r.update(ok=os.path.exists(target), coverage=cov)
except Exception as e:
    r.update(ok=False, error=str(e)[:300])
run(session, "camera mono")
rows.append(r); print(json.dumps(r), flush=True)

# Features the ray tracer does not reproduce must be refused, never rendered wrongly.
for name, setup in [("refuse_clip_plane", "surface; clip near -3 position #1"),
                    ("refuse_transparency", "surface; transparency 50 surfaces"),
                    ("refuse_silhouettes", "surface; graphics silhouettes true"),
                    ("refuse_ribbon_tethers", "show atoms; style stick"),   # tethers are 50% transparent
                    ("refuse_label", "label #1:10-12 onTop false")]:
    target = f"{out}/{name}.png"
    r = dict(case=name)
    try:
        run(session, f"close; clip off; graphics silhouettes false; open {pdb}; view; {setup}")
        run(session, f"rocm save {target} width 300 supersample 2 method rt")
        r.update(ok=False, error="ray-traced image was saved")
    except Exception as e:
        r.update(ok=not os.path.exists(target) and ("does not reproduce" in str(e) or "content the GPU renderer" in str(e)),
                 error=str(e)[:200])
    rows.append(r); print(json.dumps(r), flush=True)
run(session, "clip off; graphics silhouettes false")

# HIP RT runs in a worker process (hiprt_worker.py) from its cache directory: ChimeraX's working
# directory never changes and HIP RT's ./cache never appears in it.
r = dict(case="worker_keeps_cwd", cwd=os.getcwd())
r.update(ok=os.getcwd() == start_cwd and not os.path.exists(os.path.join(start_cwd, "cache")))
rows.append(r); print(json.dumps(r), flush=True)

# Guard: a HIP RT kernel that silently traces nothing (seen once with a cache being written by another
# process) must be refused, not saved. Simulate it by blanking the ray-traced buffer. A refused first
# render must also leave the process holding the cache lock for its next render.
import chimerax.rocm.raytrace as rt
real = rt._run_hrt


def blank(libpath, hiprt_lib, cache, arrays, params, shape):
    rc, err, buf, tm = real(libpath, hiprt_lib, cache, arrays, params, shape)
    if buf is not None:
        buf[:] = [params.background[i] for i in range(4)]     # every sample = background
    return rc, err, buf, tm


rt._run_hrt = blank
rt._first_render_done = False
target = f"{out}/guard_blank.png"
r = dict(case="guard_blank_rt_result")
try:
    run(session, f"close; open {pdb}; surface; view; rocm save {target} width 300 supersample 2 method rt")
    r.update(ok=False, error="blank ray-traced result was saved")
except Exception as e:
    r.update(ok="coverage check" in str(e) and not os.path.exists(target) and rt._first_render_done is False,
             first_render_done=rt._first_render_done, error=str(e)[:200])
finally:
    rt._run_hrt = real
rows.append(r); print(json.dumps(r), flush=True)
ok = all(r["ok"] for r in rows)
json.dump(dict(passed=ok, rows=rows), open(f"{out}/report.json", "w"), indent=1)
print(f"RT {'PASSED' if ok else 'FAILED'}: {sum(r['ok'] for r in rows)}/{len(rows)}", flush=True)
if not ok:
    os._exit(1)
