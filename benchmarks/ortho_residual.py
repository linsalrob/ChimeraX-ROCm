# SPDX-License-Identifier: MIT
"""Residual orthographic discrepancy: isolate view vector, specular, depth cue and sampling.
chimerax --offscreen --exit --script "ortho_residual.py DATA_DIR OUT" (GPU node, bundle installed)"""
import json, os, sys
import numpy as np
from PIL import Image
from chimerax.core.commands import run
data, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
rows = []
def psnr(a, b):
    a = np.asarray(Image.open(a).convert('RGB'), float); b = np.asarray(Image.open(b).convert('RGB'), float)
    m = ((a - b) ** 2).mean(); return 99.0 if m == 0 else round(float(10 * np.log10(255 ** 2 / m)), 2)
SCENES = {'sphere': 'shape sphere radius 6 color lightgray; view',
          'ubq_surface': f'open {data}/1ubq.pdb; surface; view'}
VARIANTS = {'default': '', 'dull': 'material dull', 'nodepthcue': 'lighting depthCue false',
            'flat': 'lighting flat', 'dull_nodepthcue': 'material dull; lighting depthCue false'}
for sname, setup in SCENES.items():
    for vname, extra in VARIANTS.items():
        for ss in (1, 3):
            run(session, 'close all; set bgColor white; lighting default; material default; camera mono')
            run(session, setup)
            if extra: run(session, extra)
            run(session, 'camera ortho')
            tag = f'{sname}_{vname}_ss{ss}'; size = f'width 400 height 300 supersample {ss}'
            run(session, f'save {out}/{tag}_gl.png {size}')
            r = dict(scene=sname, variant=vname, supersample=ss)
            for pv in ('0', '1'):
                os.environ['CHIMERAX_ROCM_ORTHO_PARALLEL_VIEW'] = pv
                run(session, f'rocm save {out}/{tag}_pv{pv}.png {size} quiet true')
                r['psnr_chimerax_view_vector' if pv == '0' else 'psnr_parallel_view_vector'] = psnr(f'{out}/{tag}_gl.png', f'{out}/{tag}_pv{pv}.png')
            os.environ['CHIMERAX_ROCM_ORTHO_PARALLEL_VIEW'] = '0'
            rows.append(r); print(json.dumps(r), flush=True)
json.dump(rows, open(f'{out}/ortho_residual.json', 'w'), indent=1)
