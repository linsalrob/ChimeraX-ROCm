# SPDX-License-Identifier: MIT
"""Regression test: GPU (rocm save) against ChimeraX's own OpenGL save, in one session.

Run on a GPU node (one GCD), with the bundle installed:
  LIBGL_ALWAYS_SOFTWARE=1 singularity exec --rocm -B ... chimerax.sif chimerax --offscreen --exit \
      --script "regress.py INPUT_DIR OUT_DIR [MIN_PSNR_DB=40]"
INPUT_DIR holds .pdb/.pdb.gz/.cif structures. For each one this renders the PHROG production
view (pLDDT colouring, white background, width 512, supersample 3) and, for the first one,
extra lighting/transparency/silhouette variants. Writes OUT_DIR/report.json; exits 1 on failure.
"""
import glob, json, os, sys, time
import numpy as np
from PIL import Image
from chimerax.core.commands import run

inp, out = sys.argv[1], sys.argv[2]
min_db = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
os.makedirs(out, exist_ok=True)
if session.main_view.render is None:
    sys.exit("OpenGL reference rendering is not available (use LIBGL_ALWAYS_SOFTWARE=1 with --rocm)")
run(session, 'rocm info')
rows = []


def compare(name, size='width 512 supersample 3'):
    t0 = time.time(); run(session, f'save {out}/{name}_cpu.png {size}'); tc = time.time() - t0
    t0 = time.time(); run(session, f'rocm save {out}/{name}_gpu.png {size} quiet true'); tg = time.time() - t0
    a = np.asarray(Image.open(f'{out}/{name}_cpu.png').convert('RGB'), float)
    b = np.asarray(Image.open(f'{out}/{name}_gpu.png').convert('RGB'), float)
    mse = ((a - b) ** 2).mean()
    db = float('inf') if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    r = dict(case=name, psnr_db=round(db, 2), cpu_s=round(tc, 3), gpu_s=round(tg, 3), ok=bool(db >= min_db))
    rows.append(r); print(json.dumps(r), flush=True)


files = sorted(f for e in ('*.pdb', '*.pdb.gz', '*.cif') for f in glob.glob(os.path.join(inp, e)))
if not files:
    sys.exit(f"no structures in {inp}")
for i, f in enumerate(files):
    name = os.path.basename(f).split('.')[0]
    run(session, f'open {f}'); run(session, 'color bfactor palette alphafold')
    run(session, 'set bgColor white'); run(session, 'view')
    compare(name)
    if i == 0:
        run(session, 'lighting soft'); compare(f'{name}_lighting_soft')
        run(session, 'lighting full'); compare(f'{name}_lighting_full')
        run(session, 'lighting default; graphics silhouettes true width 1.5'); compare(f'{name}_silhouettes')
        run(session, 'show cartoon; transparency 50 cartoons'); compare(f'{name}_transparent')
        run(session, 'graphics silhouettes false; transparency 0 cartoons')
    run(session, 'close all')
ok = all(r['ok'] for r in rows)
json.dump(dict(min_psnr_db=min_db, passed=ok, rows=rows), open(f'{out}/report.json', 'w'), indent=1)
print(f"REGRESSION {'PASSED' if ok else 'FAILED'}: {sum(r['ok'] for r in rows)}/{len(rows)} cases >= {min_db} dB", flush=True)
if not ok:
    os._exit(1)
