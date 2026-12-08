# SPDX-License-Identifier: MIT
"""Per-structure end-to-end timing for the PHROG sample, CPU (llvmpipe) or GPU (rocm backend).
chimerax --offscreen --nogui --exit --script "stratified.py SAMPLE_TSV DATA_DIR OUT_DIR cpu|gpu"
Records open/setup/save times, lighting chosen by ChimeraX, atoms and triangles; for the GPU path
also extraction, GPU, compositing and PNG-encode components."""
import csv, json, os, sys, time
T_SCRIPT = time.time()
from chimerax.core.commands import run
tsv, data, out, mode = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
if mode == 'gpu':
    run(session, 'rocm backend on')
    import chimerax.rocm.cmd as rc
    from PIL import Image
    _orig_save = Image.Image.save
    enc = {}
    def timed_save(self, fp, *a, **k):
        t0 = time.perf_counter(); r = _orig_save(self, fp, *a, **k); enc['s'] = time.perf_counter() - t0; return r
    Image.Image.save = timed_save
rows = []
for r in csv.DictReader(open(tsv), delimiter='\t'):
    pdb = os.path.join(data, r['pdb'])
    t0 = time.perf_counter(); run(session, f'open {pdb}'); t1 = time.perf_counter()
    run(session, 'color bfactor palette alphafold; set bgColor white; view'); t2 = time.perf_counter()
    lp = session.main_view.lighting
    lighting = 'full/soft (multishadow)' if lp.multishadow > 0 else ('shadows' if lp.shadows else 'default')
    from chimerax.atomic import all_atoms
    natoms = len(all_atoms(session))
    t3 = time.perf_counter(); run(session, f'save {out}/{os.path.basename(r["png"])} width 512 supersample 3'); t4 = time.perf_counter()
    row = dict(kind=r['kind'], pdb=r['pdb'], atoms=natoms, lighting=lighting, open_s=t1 - t0, setup_s=t2 - t1, save_s=t4 - t3,
               total_s=t4 - t0)
    if mode == 'gpu':
        st = getattr(session, '_rocm_last_stats', {})
        row.update(triangles=st.get('triangles'), extract_s=st.get('extract_s'), gpu_s=(st.get('gpu_ms') or {}).get('total', 0) / 1000,
                   composite_s=st.get('composite_s'), encode_s=enc.get('s'))
    run(session, 'close all')
    rows.append(row)
json.dump(dict(mode=mode, script_start_to_end_s=time.time() - T_SCRIPT, rows=rows), open(f'{out}/stratified_{mode}.json', 'w'), indent=1)
print('STRAT done', mode, len(rows), flush=True)
