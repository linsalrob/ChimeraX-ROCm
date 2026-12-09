# SPDX-License-Identifier: MIT
"""ChimeraX-ROCm regression suite: GPU output against ChimeraX's own OpenGL output, same session.

  LIBGL_ALWAYS_SOFTWARE=1 singularity exec --rocm -B ... chimerax.sif chimerax --offscreen --exit \
      --script "test_suite.py STRUCTURE OUT_DIR [CASE_SUBSTRING]"

STRUCTURE is a local PDB/mmCIF file (e.g. 1ubq.pdb). Each case sets up a scene, then either
  - psnr:     saves with OpenGL `save` and `rocm save`, and requires PSNR >= threshold;
  - refuse:   requires `rocm save` to refuse (unsupported content must never be silently omitted);
  - fallback: with `rocm backend on`, requires the save to fall back to OpenGL (identical image).
Writes OUT_DIR/report.json and OUT_DIR/montage.png; exits 1 if any case fails.
"""
import json, os, sys, time, traceback
import numpy as np
from PIL import Image, ImageDraw
from chimerax.core.commands import run
from chimerax.core.errors import UserError

structure, out = sys.argv[1], sys.argv[2]
only = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(out, exist_ok=True)
if session.main_view.render is None:
    sys.exit("OpenGL reference rendering unavailable (use LIBGL_ALWAYS_SOFTWARE=1 with --rocm)")
SIZE = 'width 600 height 450 supersample 3'


def scene_plane(normal, point):
    from chimerax.graphics import SceneClipPlane
    session.main_view.clip_planes.add_plane(SceneClipPlane('test', np.array(normal, float), np.array(point, float)))


def set_attr(attr, value, model='#2'):
    from chimerax.core.commands import run as r
    for m in session.models.list():
        if m.id_string == model.lstrip('#'):
            for d in m.all_drawings():
                setattr(d, attr, value)


def shapes():
    run(session, 'close all; set bgColor white; lighting default; graphics silhouettes false; camera mono')
    run(session, 'shape sphere radius 5 center 0,0,0 color tomato')
    run(session, 'shape cylinder radius 2 height 14 center 9,0,0 color cornflowerblue')
    run(session, 'shape rectangle width 6 height 6 slab 6 center -9,0,0 color forestgreen')
    run(session, 'view; turn x 20; turn y 30')


def struct(extra=''):
    run(session, 'close all; set bgColor white; lighting default; graphics silhouettes false; camera mono')
    run(session, f'open {structure}')
    run(session, 'view')
    if extra:
        run(session, extra)


# (name, kind, setup, threshold_db)
CASES = [
    # geometry and colour
    ('shapes_basic', 'psnr', shapes, 40),
    ('cartoon_rainbow', 'psnr', lambda: struct('rainbow'), 40),
    ('sticks_byhetero', 'psnr', lambda: struct('show atoms; style stick; color byhetero'), 38),
    ('spheres_bychain', 'psnr', lambda: struct('show atoms; style sphere; color bychain'), 40),
    ('surface_bfactor', 'psnr', lambda: struct('surface; color bfactor'), 40),
    ('surface_vertex_zone', 'psnr', lambda: struct('surface; color zone #1 near #1:1-20 distance 6'), 40),
    # lighting presets and shadows
    ('lighting_simple', 'psnr', lambda: struct('show atoms; style sphere; lighting simple'), 40),
    ('lighting_soft', 'psnr', lambda: struct('show atoms; style sphere; lighting soft'), 40),
    ('lighting_full', 'psnr', lambda: struct('show atoms; style sphere; lighting full'), 40),
    ('lighting_flat', 'psnr', lambda: struct('show atoms; style sphere; lighting flat'), 38),
    ('lighting_gentle', 'psnr', lambda: struct('surface; lighting gentle'), 40),
    ('key_shadow_only', 'psnr', lambda: struct('show atoms; style sphere; lighting shadows true'), 40),
    ('no_depth_cue', 'psnr', lambda: struct('surface; lighting depthCue false'), 40),
    # transparency and silhouettes
    ('transparent_surface', 'psnr', lambda: struct('surface; transparency 50 surfaces'), 40),
    ('transparent_silhouettes', 'psnr', lambda: struct('surface; transparency 70 surfaces; graphics silhouettes true width 2'), 38),
    ('silhouettes_w1', 'psnr', lambda: struct('graphics silhouettes true width 1'), 38),
    ('silhouettes_w3_red', 'psnr', lambda: struct('show atoms; style stick; graphics silhouettes true width 3 color red depthJump 0.01'), 36),
    # projection
    ('ortho', 'psnr', lambda: struct('surface; camera ortho'), 40),
    ('ortho_silhouettes', 'psnr', lambda: struct('show atoms; style stick; graphics silhouettes true width 2; camera ortho'), 30),
    ('fov_60', 'psnr', lambda: struct('surface; camera mono fieldOfView 60; view'), 40),
    # clipping
    ('clip_near_far', 'psnr', lambda: struct('surface; clip near -4 far 4 position #1'), 38),
    ('clip_scene_plane', 'psnr', lambda: (struct('surface; lighting soft'), scene_plane((1, 0.3, 0), (30, 28, 15))), 38),
    ('near_plane_inside', 'psnr', lambda: struct('surface; zoom 6'), 38),
    # per-drawing attributes
    ('unlit_drawing', 'psnr', lambda: (shapes(), set_attr('use_lighting', False, '#2')), 40),
    ('transparent_cast_shadows', 'psnr', lambda: (struct('show atoms; style sphere; surface; transparency 60 surfaces; lighting shadows true'),
                                                  setattr(session.main_view.material, 'transparent_cast_shadows', True)), 38),
    ('no_accept_shadow', 'psnr', lambda: (shapes(), run(session, 'lighting full'), set_attr('accept_multishadow', False, '#1'), set_attr('accept_shadow', False, '#1')), 40),
    # background
    ('black_background', 'psnr', lambda: struct('surface; set bgColor black'), 40),
    # labels and 2D overlays: composited from ChimeraX's own OpenGL over the GPU image
    ('overlay_2dlabel', 'psnr', lambda: struct('surface; 2dlabels text "Ubiquitin" xpos 0.1 ypos 0.9 size 30 color black'), 38),
    ('overlay_color_key', 'psnr', lambda: struct('surface; color bfactor; key blue:low white: red:high pos 0.1,0.1 size 0.3,0.05'), 38),
    ('label_3d_on_top', 'psnr', lambda: struct('show atoms; style stick; label #1:10-14 height 1.5'), 36),
    ('label_3d_on_top_lighting_full', 'psnr', lambda: struct('surface; lighting full; label #1:20-22 height 2'), 36),
    # unsupported content: must be refused / fall back, never silently omitted
    ('refuse_label_not_on_top', 'refuse', lambda: struct('label #1:10-12 onTop false'), None),
    ('refuse_mesh', 'refuse', lambda: struct('surface; surface style #1 mesh'), None),
    ('refuse_highlight', 'refuse', lambda: struct('select #1:1-10'), None),
    ('fallback_label_not_on_top', 'fallback', lambda: struct('label #1:10-12 onTop false'), None),
]

run(session, 'rocm info')
rows, tiles = [], []
for name, kind, setup, thr in CASES:
    if only and only not in name:
        continue
    r = dict(case=name, kind=kind)
    try:
        setup()
        cpu, gpu = f'{out}/{name}_cpu.png', f'{out}/{name}_gpu.png'
        if kind == 'refuse':
            try:
                run(session, f'rocm save {gpu} {SIZE}')
                r.update(ok=False, note='rocm save did not refuse')
            except UserError as e:
                r.update(ok=True, note=str(e)[:160])
        else:
            t0 = time.time(); run(session, f'save {cpu} {SIZE}'); r['cpu_s'] = round(time.time() - t0, 3)
            if kind == 'fallback':
                run(session, 'rocm backend on')
                t0 = time.time(); run(session, f'save {gpu} {SIZE}'); r['gpu_s'] = round(time.time() - t0, 3)
                run(session, 'rocm backend off')
            else:
                t0 = time.time(); run(session, f'rocm save {gpu} {SIZE} quiet true'); r['gpu_s'] = round(time.time() - t0, 3)
                st = session._rocm_last_stats
                r['near_clipped'] = st.get('near_clipped_triangles'); r['clip_planes'] = st.get('clip_planes')
            a = np.asarray(Image.open(cpu).convert('RGB'), float); b = np.asarray(Image.open(gpu).convert('RGB'), float)
            mse = ((a - b) ** 2).mean()
            db = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
            r['psnr_db'] = round(float(db), 2)
            r['ok'] = bool(db >= (thr if thr is not None else 99.0))
            r['threshold_db'] = thr if thr is not None else 'identical'
            h = 220; w = int(a.shape[1] * h / a.shape[0])
            t = Image.new('RGB', (3 * w, h + 16), 'white')
            for k, im in enumerate((a, b, np.clip(255 - np.abs(a - b).mean(2, keepdims=True).repeat(3, 2) * 4, 0, 255))):
                t.paste(Image.fromarray(im.astype(np.uint8)).resize((w, h)), (k * w, 16))
            ImageDraw.Draw(t).text((3, 2), f"{name}  {r['psnr_db']} dB  {'ok' if r['ok'] else 'FAIL'}   (OpenGL | GPU | 4x diff)", fill='black')
            tiles.append(t)
    except Exception as e:
        r.update(ok=False, note='exception: ' + ''.join(traceback.format_exception_only(type(e), e)).strip()[:300])
    rows.append(r)
    print(json.dumps(r), flush=True)
    run(session, 'close all; clip off; rocm backend off')
    session.main_view.material.transparent_cast_shadows = False
# rocm export must not silently omit content the GPU path cannot draw (refuse, or omit with a warning).
if not only:
    r = dict(case='export_refuses_unsupported', kind='refuse')
    npz = f'{out}/export_label.npz'
    try:
        struct('label #1:10-12 onTop false')
        try:
            run(session, f'rocm export {npz}')
            r.update(ok=False, note='rocm export did not refuse')
        except UserError as e:
            run(session, f'rocm export {npz} allowUnsupported true')
            r.update(ok='omit' in str(e) and os.path.exists(npz), note=str(e)[:160])
    except Exception as e:
        r.update(ok=False, note='exception: ' + str(e)[:300])
    rows.append(r); print(json.dumps(r), flush=True)
    run(session, 'close all; clip off; rocm backend off')
if tiles:
    W = max(t.width for t in tiles); m = Image.new('RGB', (W, sum(t.height for t in tiles)), 'white'); y = 0
    for t in tiles:
        m.paste(t, (0, y)); y += t.height
    m.save(f'{out}/montage.png')
ok = all(r['ok'] for r in rows)
json.dump(dict(passed=ok, rows=rows), open(f'{out}/report.json', 'w'), indent=1)
print(f"SUITE {'PASSED' if ok else 'FAILED'}: {sum(r['ok'] for r in rows)}/{len(rows)}", flush=True)
if not ok:
    os._exit(1)
