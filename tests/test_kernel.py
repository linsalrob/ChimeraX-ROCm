# SPDX-License-Identifier: MIT
"""Standalone kernel test (no ChimeraX): exact visibility vs a float64 CPU ray caster, and throughput.

Usage: python3 test_standalone.py OUTDIR
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import renderer as chxhip  # noqa: E402  (src/renderer.py, library src/lib/libchxhip.so)

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1234)
report = {}


def icosphere(subdiv):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t],
                  [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1)[:, None]
    for _ in range(subdiv):
        verts = list(v); cache = {}
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = verts[a] + verts[b]; verts.append(m / np.linalg.norm(m)); cache[k] = len(verts) - 1
            return cache[k]
        nf = []
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(verts), np.array(nf)
    return v.astype(np.float32), f.astype(np.int32)


def spheres(centers, radii, colors, subdiv):
    sv, sf = icosphere(subdiv)
    n = len(centers)
    V = (sv[None] * radii[:, None, None] + centers[:, None, :]).reshape(-1, 3)
    N = np.broadcast_to(sv[None], (n,) + sv.shape).reshape(-1, 3)
    Ccol = np.repeat(colors, len(sv), axis=0)
    F = (sf[None] + (np.arange(n) * len(sv))[:, None, None]).reshape(-1, 3)
    return V.astype(np.float32), N.astype(np.float32), Ccol.astype(np.uint8), F.astype(np.int32)


def cpu_reference_ids(V, F, params):
    """Brute-force CPU ray casting of every pixel centre against every triangle (float64).
    Hits count only between the near and far planes (eye depth = tt, since d.z = -1), as in GL."""
    W, H = params.width, params.height
    cam = np.array(params.camera, float).reshape(3, 4)
    R, t = cam[:, :3], cam[:, 3]
    Vc = (V.astype(float) - t) @ R            # scene -> camera (x_c = R^T (x - t))
    s = (0.5 * W) / np.tan(np.radians(params.field_of_view) / 2)
    px, py = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    D = np.stack([(px - W / 2) / s, -(py - H / 2) / s, -np.ones_like(px)], -1).reshape(-1, 3)
    A, B, Cc = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
    e1, e2 = B - A, Cc - A
    best_t = np.full(len(D), np.inf); best_id = np.full(len(D), -1)
    for i0 in range(0, len(D), 512):
        d = D[i0:i0 + 512][:, None, :]
        pv = np.cross(d, e2[None]); det = np.einsum('rtk,tk->rt', pv, e1)
        ok = np.abs(det) > 1e-18
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        u = np.einsum('tk,rtk->rt', -A, pv) * inv          # tvec = origin - A = -A
        q = np.cross(-A, e1)                                 # (T,3), ray independent
        v = np.einsum('rk,tk->rt', d[:, 0], q) * inv
        tt = np.einsum('tk,tk->t', e2, q)[None] * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (tt >= params.near_clip) & (tt <= params.far_clip)
        tt = np.where(hit, tt, np.inf)
        j = np.argmin(tt, axis=1)
        best_t[i0:i0 + 512] = tt[np.arange(len(j)), j]; best_id[i0:i0 + 512] = np.where(np.isinf(best_t[i0:i0 + 512]), -1, j)
    return best_id.reshape(H, W), best_t.reshape(H, W)


r = chxhip.Renderer()
report["device"] = r.device_info()
print("DEVICE", report["device"], flush=True)

# ---- 1. correctness: visibility buffer vs CPU ray casting --------------------------------
cen = rng.uniform(-3, 3, (12, 3)).astype(np.float32); cen[:, 2] *= 0.5
rad = rng.uniform(0.8, 1.6, 12).astype(np.float32)
col = np.concatenate([rng.integers(40, 255, (12, 3)), np.full((12, 1), 255)], 1)
V, N, Cc, F = spheres(cen, rad, col, 3)
p = chxhip.default_params(192, 160)
p.camera[:] = chxhip.camera_looking_at((0, 0, 18), (0, 0, 0)).ravel().tolist()
p.near_clip, p.far_clip = 5.0, 30.0
gpu_ids = r.visibility(V, F, p)
t0 = time.time(); ref_ids, ref_t = cpu_reference_ids(V, F, p); cpu_s = time.time() - t0
cov_g, cov_c = gpu_ids >= 0, ref_ids >= 0
same = gpu_ids == ref_ids
diff = ~same
# Where ids differ, both triangles must lie at (nearly) the same depth (shared edge / tie)
# or the pixel centre must sit on the silhouette edge (coverage disagreement).
sph_g = np.where(cov_g, gpu_ids // (len(F) // 12), -1)
sph_c = np.where(cov_c, ref_ids // (len(F) // 12), -1)
report["validation"] = dict(
    image=[192, 160], triangles=int(len(F)), cpu_reference_seconds=round(cpu_s, 1),
    pixels=int(gpu_ids.size), coverage_gpu=int(cov_g.sum()), coverage_cpu=int(cov_c.sum()),
    triangle_id_mismatch=int(diff.sum()),
    sphere_id_mismatch=int((sph_g != sph_c).sum()),
    coverage_mismatch=int((cov_g != cov_c).sum()))
print("VALIDATION", report["validation"], flush=True)
Image.fromarray(((sph_g != sph_c) * 255).astype(np.uint8)).save(f"{out}/validation_sphere_mismatch.png")

# ---- 1b. near and far planes cutting through the scene -----------------------------------
# Spheres span eye depths of about 15-21; these planes cut some open at the front (the inside shows)
# and remove the far part of others, and whole spheres lie beyond the far plane.
p.near_clip, p.far_clip = 15.5, 17.5
gpu_ids = r.visibility(V, F, p)
ref_ids, _ = cpu_reference_ids(V, F, p)
unclipped = int(cov_c.sum())
cov_g, cov_c = gpu_ids >= 0, ref_ids >= 0
report["clip_validation"] = dict(
    near_clip=15.5, far_clip=17.5, pixels=int(gpu_ids.size), coverage_gpu=int(cov_g.sum()),
    coverage_cpu=int(cov_c.sum()), coverage_unclipped=unclipped,
    triangle_id_mismatch=int((gpu_ids != ref_ids).sum()), coverage_mismatch=int((cov_g != cov_c).sum()))
print("CLIP VALIDATION", report["clip_validation"], flush=True)

# ---- 1c. invalid input is refused on the host, before any kernel runs --------------------
bad = F.copy(); bad[0, 0] = len(V)                 # index one past the end
refused = []
for name, call in [("render", lambda: r.render(V, N, Cc, bad, p)), ("visibility", lambda: r.visibility(V, bad, p)),
                   ("render_short_normals", lambda: r.render(V, N[:-1], Cc, F, p))]:
    try:
        call(); refused.append(dict(call=name, refused=False))
    except ValueError as e:
        refused.append(dict(call=name, refused=True, error=str(e)))
# The mesh entry points (render_meshes, GPUScene.set_meshes) take the native lengths from the
# arrays they are given: malformed shapes must be refused, never passed on with the wrong length.
ident = np.array([[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]], np.float32)
def mesh(**kw):
    m = dict(vertices=V, normals=N, triangles=F, instances=ident, vertex_colors=Cc)
    m.update(kw)
    return m
gs = chxhip.GPUScene(r)
big = chxhip.default_params(p.width, p.height, 1); big.supersample = 70000
for name, call in [
        ("render_meshes_vertices_not_multiple_of_3", lambda: r.render_meshes([mesh(vertices=V.ravel()[:-1])], p)),
        ("render_meshes_triangles_two_columns", lambda: r.render_meshes([mesh(triangles=F[:, :2])], p)),
        ("render_meshes_rgb_vertex_colours", lambda: r.render_meshes([mesh(vertex_colors=Cc[:, :3])], p)),
        ("render_meshes_short_normals", lambda: r.render_meshes([mesh(normals=N.ravel()[:-3])], p)),
        ("render_meshes_instance_colour_count", lambda: r.render_meshes(
            [mesh(vertex_colors=None, instance_colors=np.full((2, 4), 255, np.uint8))], p)),
        ("set_meshes_flat_vertex_colours_short", lambda: gs.set_meshes([mesh(vertex_colors=Cc.ravel()[:-4])])),
        ("set_meshes_bad_index", lambda: gs.set_meshes([mesh(triangles=bad)])),
        ("render_supersample_overflow", lambda: r.render(V, N, Cc, F, big))]:
    try:
        call(); refused.append(dict(call=name, refused=False))
    except ValueError as e:
        refused.append(dict(call=name, refused=True, error=str(e)))
# The library repeats the size check (a caller that bypasses the Python wrapper).
try:
    tmb = chxhip.ChxTimings()
    r._call(r.lib.chx_render, V, N, Cc, F, len(V), len(F), chxhip.C.byref(big),
            np.zeros((big.height, big.width, 4), np.uint8), chxhip.C.byref(tmb))
    refused.append(dict(call="native_supersample_overflow", refused=False))
except RuntimeError as e:
    refused.append(dict(call="native_supersample_overflow", refused="invalid image size" in str(e), error=str(e)))
# Flat arrays are accepted and give the same image as 2-D ones (lengths from the reshaped arrays).
a2, _ = r.render_meshes([mesh()], p)
a1, _ = r.render_meshes([mesh(vertices=V.ravel(), normals=N.ravel(), triangles=F.ravel(),
                              vertex_colors=Cc.ravel(), instances=ident.ravel())], p)
del gs
report["input_validation"] = dict(cases=refused, all_refused=all(c["refused"] for c in refused),
                                  flat_arrays_identical=bool(np.array_equal(a1, a2)))
print("INPUT VALIDATION", report["input_validation"], flush=True)

# ---- 2. lit image, small scene ----------------------------------------------------------
p = chxhip.default_params(800, 600, 3)
p.camera[:] = chxhip.camera_looking_at((0, 0, 18), (0, 0, 0)).ravel().tolist()
p.near_clip, p.far_clip = 5.0, 30.0
p.silhouettes = 1; p.silhouette_thickness = 2
p.background[:] = [1, 1, 1, 1]
img, tm = r.render(V, N, Cc, F, p)
Image.fromarray(img[:, :, :3]).save(f"{out}/spheres_small.png")
report["small_scene"] = dict(triangles=int(len(F)), size=[800, 600], supersample=3, timings_ms=tm)
print("SMALL", tm, flush=True)

# ---- 3. performance: ~2.6M triangles, 2000x2000 supersample 3 --------------------------
n = 2000
cen = rng.uniform(-40, 40, (n, 3)).astype(np.float32)
rad = rng.uniform(1.0, 3.0, n).astype(np.float32)
col = np.concatenate([rng.integers(40, 255, (n, 3)), np.full((n, 1), 255)], 1)
V, N, Cc, F = spheres(cen, rad, col, 4)
p = chxhip.default_params(2000, 2000, 3)
p.camera[:] = chxhip.camera_looking_at((0, 0, 170), (0, 0, 0)).ravel().tolist()
p.near_clip, p.far_clip = 120.0, 220.0
p.silhouettes = 1
p.depth_cue = 1; p.depth_cue_start = 170.0; p.depth_cue_end = 220.0
runs = []
for i in range(4):
    t0 = time.time(); img, tm = r.render(V, N, Cc, F, p); wall = time.time() - t0
    tm["wall_s"] = wall; runs.append(tm)
    print(f"BIG run {i}: wall {wall:.3f}s gpu_total {tm['total']:.1f}ms raster {tm['raster']:.1f}ms "
          f"shade {tm['shade']:.1f}ms upload {tm['upload']:.1f}ms", flush=True)
Image.fromarray(img[:, :, :3]).save(f"{out}/spheres_big.png")
report["big_scene"] = dict(triangles=int(len(F)), vertices=int(len(V)), size=[2000, 2000],
                           supersample=3, runs=runs)
json.dump(report, open(f"{out}/report.json", "w"), indent=1)
print("DONE")
