# SPDX-License-Identifier: MIT
"""Orthographic silhouette study: minimal synthetic scenes, OpenGL vs GPU with sample spread 1.0 and 0.5.
chimerax --offscreen --exit --script "ortho_study.py OUT"  (bundle installed, GPU node)"""
import json, os, sys
import numpy as np
from PIL import Image
from chimerax.core.commands import run
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
rows = []

def psnr(a, b):
    a = np.asarray(Image.open(a).convert('RGB'), float); b = np.asarray(Image.open(b).convert('RGB'), float)
    m = ((a - b) ** 2).mean(); return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)

def dark(f):   # fraction of near-black (silhouette) pixels
    a = np.asarray(Image.open(f).convert('L'), float); return float((a < 40).mean())

SCENES = {
    'box':      'shape rectangle width 10 height 10 slab 10 color lightgray; view; turn y 30; turn x 20',
    'two_boxes':'shape rectangle width 10 height 10 slab 10 color lightgray; shape rectangle width 6 height 6 slab 6 center 4,4,12 color tan; view; turn y 25',
    'sphere':   'shape sphere radius 6 color lightgray; view',
    'cylinders':'shape cylinder radius 0.6 height 20 color lightgray; shape cylinder radius 0.6 height 20 center 3,0,0 rotation 0,0,1,40 color lightgray; view',
}
for sname, setup in SCENES.items():
    for cam in ('mono', 'ortho'):
        for width in (1, 2, 3):
            for ss in (1, 3):
                run(session, 'close all; set bgColor white; lighting default; camera mono')
                run(session, setup)
                run(session, f'graphics silhouettes true width {width}; camera {cam}')
                tag = f'{sname}_{cam}_w{width}_ss{ss}'
                size = f'width 400 height 300 supersample {ss}'
                run(session, f'save {out}/{tag}_cpu.png {size}')
                r = dict(scene=sname, camera=cam, width=width, supersample=ss, dark_cpu=round(dark(f'{out}/{tag}_cpu.png'), 5))
                for spread in ('1.0', '0.5'):
                    os.environ['CHIMERAX_ROCM_ORTHO_SPREAD'] = spread
                    run(session, f'rocm save {out}/{tag}_gpu{spread}.png {size} quiet true')
                    r[f'psnr_spread{spread}'] = round(psnr(f'{out}/{tag}_cpu.png', f'{out}/{tag}_gpu{spread}.png'), 2)
                    r[f'dark_gpu{spread}'] = round(dark(f'{out}/{tag}_gpu{spread}.png'), 5)
                rows.append(r); print(json.dumps(r), flush=True)
json.dump(rows, open(f'{out}/ortho_study.json', 'w'), indent=1)
