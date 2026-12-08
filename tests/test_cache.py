# SPDX-License-Identifier: MIT
"""Geometry / shadow-map cache regression: no stale frames.

  chimerax --offscreen --exit --script "test_cache.py DATA_DIR OUT_DIR"

Steps through a sequence of scene changes (camera, colours, transforms, visibility, surfaces,
transparency, clipping, lighting, coordinates, trajectory frames, in-place vertex edits). After
each step the GPU image rendered WITH the cache must be bit-identical to one rendered WITHOUT it,
and close to ChimeraX's own OpenGL image. Writes OUT_DIR/report.json; exits 1 on failure.
"""
import json, os, sys
import numpy as np
from PIL import Image
from chimerax.core.commands import run

data, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
import chimerax.rocm.scene as sc
W, H, SS = 400, 300, 3
rows = []


def check(name, min_db=40.0):
    img_c, st_c = sc.render_image(session, W, H, SS, cache=True)
    img_n, _ = sc.render_image(session, W, H, SS, cache=False)
    run(session, f"save {out}/{name}_gl.png width {W} height {H} supersample {SS}")
    a = np.asarray(img_c); b = np.asarray(img_n)
    g = np.asarray(Image.open(f"{out}/{name}_gl.png").convert("RGB"), float)
    mse = ((a.astype(float) - g) ** 2).mean()
    db = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    img_c.save(f"{out}/{name}_gpu.png")
    r = dict(step=name, cached_equals_uncached=bool(np.array_equal(a, b)), psnr_vs_opengl=round(float(db), 2),
             geometry_cached=st_c.get("geometry_cached"), shadow_maps_reused=st_c["gpu_ms"].get("shadow_maps_reused"))
    r["ok"] = bool(r["cached_equals_uncached"] and db >= min_db)
    rows.append(r); print(json.dumps(r), flush=True)


run(session, f"open {data}/1ubq.pdb; set bgColor white; show atoms; style stick; lighting full; view")
check("initial")
run(session, "turn y 40"); check("camera_turn")                       # geometry reused, key map rebuilt
check("unchanged_repeat")                                              # everything reused
run(session, "color /A:1-30 red"); check("instance_colours")
run(session, "move x 5 models #1"); check("model_transform")
run(session, "hide /A:1-20 atoms"); check("visibility_atoms")
run(session, "cartoon hide /A:40-60"); check("visibility_ribbon")
run(session, "surface; color zone #1 near #1/A:1-20 distance 5"); check("surface_vertex_colours")
run(session, "transparency 50 surfaces"); check("transparency")
run(session, "clip near -3 position #1"); check("clip_plane", 38)
run(session, "clip off; lighting soft"); check("lighting_change")
run(session, "move x 2 atoms /A:10-20"); check("atom_coordinates")
run(session, "surface hide; transparency 0")
# in-place vertex edit reported to ChimeraX, without replacing the array object
m = [d for d in session.models.list() if d.id_string == "1"][0]
surf = [d for d in m.all_drawings() if d.vertices is not None and len(d.vertices) > 1000 and d.display]
if surf:
    # In-place edit of a vertex array, reported with redraw_needed(shape_changed=True). ChimeraX's own
    # OpenGL path keeps its old vertex buffer in this case (it only re-uploads after set_geometry), so
    # the OpenGL reference is refreshed via set_geometry before comparing; the GPU path must pick up
    # the edit from the shape-changed trigger alone (image must change, cached == uncached).
    before, _ = sc.render_image(session, W, H, SS, cache=True)
    d = surf[0]
    v = d.vertices
    v[:] = v + np.float32(0.6)
    d.redraw_needed(shape_changed=True)
    after_c, _ = sc.render_image(session, W, H, SS, cache=True)
    after_n, _ = sc.render_image(session, W, H, SS, cache=False)
    changed = not np.array_equal(np.asarray(before), np.asarray(after_c))
    d.set_geometry(d.vertices.copy(), d.normals, d.triangles)    # make ChimeraX's OpenGL re-upload
    run(session, f"save {out}/in_place_gl.png width {W} height {H} supersample {SS}")
    g = np.asarray(Image.open(f"{out}/in_place_gl.png").convert("RGB"), float)
    mse = ((np.asarray(after_c).astype(float) - g) ** 2).mean()
    db = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    r = dict(step="in_place_vertex_edit", image_changed=changed,
             cached_equals_uncached=bool(np.array_equal(np.asarray(after_c), np.asarray(after_n))),
             psnr_vs_opengl_after_set_geometry=round(float(db), 2))
    r["ok"] = bool(changed and r["cached_equals_uncached"] and db >= 40)
    rows.append(r); print(json.dumps(r), flush=True)
run(session, f"close; open {data}/1D3Z.pdb coordsets true; set bgColor white; lighting full; view")
check("trajectory_frame1")
for frame in (3, 6, 9):
    run(session, f"coordset #1 {frame}; wait 1"); check(f"trajectory_frame{frame}")

ok = all(r["ok"] for r in rows)
json.dump(dict(passed=ok, rows=rows), open(f"{out}/report.json", "w"), indent=1)
print(f"CACHE {'PASSED' if ok else 'FAILED'}: {sum(r['ok'] for r in rows)}/{len(rows)}", flush=True)
if not ok:
    os._exit(1)
