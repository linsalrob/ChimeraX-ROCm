# SPDX-License-Identifier: MIT
"""Movie recording through View.image_rgba: OpenGL vs GPU backend, frame by frame.
chimerax --offscreen --exit --script "movie_test.py STRUCTURE OUT NFRAMES" (GPU node, bundle installed)"""
import glob, json, os, sys, time
import numpy as np
from PIL import Image
from chimerax.core.commands import run
structure, out, nf = sys.argv[1], sys.argv[2], int(sys.argv[3])
import chimerax.rocm.scene as sc
frames = []
_orig = sc.render_image
def _wrapped(*a, **k):
    img, st = _orig(*a, **k)
    g = st['gpu_ms']
    frames.append(dict(geometry_cached=st.get('geometry_cached'), shadow_maps_reused=g.get('shadow_maps_reused'),
                       gpu_ms=round(g['total'], 1), shadow_ms=round(g['shadow'], 1), upload_ms=round(g['upload'], 1),
                       extract_ms=round(1000 * st['extract_s'], 1)))
    return img, st
sc.render_image = _wrapped
res = {}
for mode in ('opengl', 'gpu'):
    d = f'{out}/{mode}'; os.makedirs(d, exist_ok=True)
    for f in glob.glob(d + '/*'): os.remove(f)
    run(session, f'close all; open {structure}; color bfactor palette alphafold; set bgColor white; view; lighting full')
    run(session, 'rocm backend on' if mode == 'gpu' else 'rocm backend off')
    t0 = time.time()
    run(session, f'movie record size 640,480 supersample 3 directory {d} format png')
    run(session, f'turn y {360 / nf} {nf}; wait {nf}')
    run(session, 'movie stop')
    t_rec = time.time() - t0
    t1 = time.time()
    run(session, f'movie encode output {out}/{mode}.mp4 quality high resetMode keep wait true')
    t_enc = time.time() - t1
    res[mode] = dict(record_s=round(t_rec, 2), encode_s=round(t_enc, 2), end_to_end_s=round(t_rec + t_enc, 2),
                     frames=len(glob.glob(d + '/*.png')))
    print(mode, json.dumps(res[mode]), flush=True)
run(session, 'rocm backend off')
fa = sorted(glob.glob(f'{out}/opengl/*.png')); fg = sorted(glob.glob(f'{out}/gpu/*.png'))
ps = []
for a, b in zip(fa, fg):
    x = np.asarray(Image.open(a).convert('RGB'), float); y = np.asarray(Image.open(b).convert('RGB'), float)
    m = ((x - y) ** 2).mean(); ps.append(99.0 if m == 0 else 10 * np.log10(255 ** 2 / m))
res['frame_psnr_db'] = dict(min=round(min(ps), 2), median=round(float(np.median(ps)), 2), n=len(ps))
res['gpu_frames'] = frames
res['speedup_record'] = round(res['opengl']['record_s'] / res['gpu']['record_s'], 1)
res['speedup_end_to_end'] = round(res['opengl']['end_to_end_s'] / res['gpu']['end_to_end_s'], 1)
json.dump(res, open(f'{out}/movie.json', 'w'), indent=1)
print("MOVIE", json.dumps({k: v for k, v in res.items() if k != 'gpu_frames'}), flush=True)
print("first frames", frames[:3], flush=True)
