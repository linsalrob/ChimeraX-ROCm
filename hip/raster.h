// SPDX-License-Identifier: MIT
// ChimeraX-ROCm. Copyright (c) 2026 Robert A. Edwards. Original code; see LICENSES/MIT.txt.
//
// Compute-only triangle rasteriser: instance expansion, clip planes, depth-only shadow-map
// rasterisation and PCF lookup (OpenGL sampler2DShadow semantics), camera transform, projection
// with supersample positions, near-plane clipping (Sutherland-Hodgman), visibility-buffer
// rasterisation (64-bit atomicMin of depth and triangle id), GL window depth, alpha blending,
// box-filter resolve. Independent of any lighting model: the shading model is supplied by
// chimerax_shading.h (ChimeraX-compatible, LGPL-2.1-only) or basic_shading.h (MIT).
// Included into chxhip.hip (one translation unit).
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include "chx_api.h"

struct f3 { float x, y, z; };
__device__ __forceinline__ f3 mk(float x, float y, float z) { return {x, y, z}; }
__device__ __forceinline__ f3 sub(f3 a, f3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ __forceinline__ f3 add(f3 a, f3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ __forceinline__ f3 mul(f3 a, float s) { return {a.x*s, a.y*s, a.z*s}; }
__device__ __forceinline__ float dot(f3 a, f3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ __forceinline__ f3 cross(f3 a, f3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
__device__ __forceinline__ f3 norm(f3 a) { float l = sqrtf(dot(a, a)); return l > 0 ? mul(a, 1.0f/l) : a; }
__device__ __forceinline__ float edge(float ax, float ay, float bx, float by, float px, float py) {
  return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

__constant__ ChxParams P;
struct ShadowConst { int key_enabled, key_size; float key_bias; float key_stf[12];
                     int ms_count, ms_atlas; float ms_bias; };
__constant__ ShadowConst SH;
__constant__ float CLIPC[8][4];       // clip planes in camera coordinates

// ---- instance expansion -------------------------------------------------------------------
__global__ void k_expand_verts(const float* __restrict__ v, const float* __restrict__ n,
                               const uint8_t* __restrict__ vcol, int nv,
                               const float* __restrict__ inst, const uint8_t* __restrict__ icol, int ninst,
                               float* __restrict__ ov, float* __restrict__ on, uint8_t* __restrict__ oc) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)nv * ninst) return;
  int i = (int)(idx / nv), j = (int)(idx % nv);
  const float* m = inst + 12 * (size_t)i;
  float x = v[3*j], y = v[3*j+1], z = v[3*j+2];
  ov[3*idx]   = m[0]*x + m[1]*y + m[2]*z + m[3];
  ov[3*idx+1] = m[4]*x + m[5]*y + m[6]*z + m[7];
  ov[3*idx+2] = m[8]*x + m[9]*y + m[10]*z + m[11];
  float a = n[3*j], b = n[3*j+1], c = n[3*j+2];
  // 3x3 part of the placement, not its inverse transpose: what ChimeraX's vertex shader does
  // (instance_placement * vec4(normal, 0)), so non-uniform scaling is lit identically.
  float nx = m[0]*a + m[1]*b + m[2]*c, ny = m[4]*a + m[5]*b + m[6]*c, nz = m[8]*a + m[9]*b + m[10]*c;
  float l = sqrtf(nx*nx + ny*ny + nz*nz); l = l > 0.f ? 1.f / l : 0.f;
  on[3*idx] = nx * l; on[3*idx+1] = ny * l; on[3*idx+2] = nz * l;
  const uint8_t* c4 = vcol ? vcol + 4 * (size_t)j : icol + 4 * (size_t)i;
  oc[4*idx] = c4[0]; oc[4*idx+1] = c4[1]; oc[4*idx+2] = c4[2]; oc[4*idx+3] = c4[3];
}

__global__ void k_expand_tris(const int32_t* __restrict__ t, int nt, int nv, int ninst, int vbase,
                              int cast, int mflags, const uint8_t* __restrict__ colors,
                              int32_t* __restrict__ ot, uint8_t* __restrict__ oflag) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)nt * ninst) return;
  int i = (int)(idx / nt), k = (int)(idx % nt);
  int off = vbase + i * nv;
  int a = t[3*k] + off, b = t[3*k+1] + off, c = t[3*k+2] + off;
  ot[3*idx] = a; ot[3*idx+1] = b; ot[3*idx+2] = c;
  int amin = min(colors[4*(size_t)a+3], min(colors[4*(size_t)b+3], colors[4*(size_t)c+3]));
  bool transp = amin < 253;                              // ChimeraX opaque pass keeps alpha >= 0.99
  int f = mflags & (F_UNLIT | F_NOSHADOW | F_NOMS | F_NODC | F_NOCLIP);
  if (transp) f |= F_TRANSP;
  // cast: 0 none, 1 opaque triangles (material.transparent_cast_shadows False, the default),
  // 2 all triangles (transparent_cast_shadows True: ChimeraX draw_depth(opaque_only=False))
  if (cast == 2 || (cast && !transp)) f |= F_CAST;
  oflag[idx] = (uint8_t)f;
}

// ---- clip planes --------------------------------------------------------------------------
__device__ __forceinline__ bool clipped_camera(f3 p) {     // p in camera coordinates
  for (int i = 0; i < P.num_clip_planes; ++i)
    if (CLIPC[i][0]*p.x + CLIPC[i][1]*p.y + CLIPC[i][2]*p.z + CLIPC[i][3] < 0.f) return true;
  return false;
}
__device__ __forceinline__ bool clipped_scene(float x, float y, float z) {
  for (int i = 0; i < P.num_clip_planes; ++i)
    if (P.clip_planes[i][0]*x + P.clip_planes[i][1]*y + P.clip_planes[i][2]*z + P.clip_planes[i][3] < 0.f) return true;
  return false;
}

// ---- shadow maps ----------------------------------------------------------------------------
__global__ void k_fill_u32(unsigned* a, size_t n, unsigned val) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = val;
}

// Depth-only orthographic raster of shadow-casting triangles into tile l (grid.y) of the map.
// Clip planes apply, as in ChimeraX where they stay enabled during the shadow depth passes.
__global__ void k_shadow_raster(const float* __restrict__ v, const int32_t* __restrict__ tri,
                                const uint8_t* __restrict__ flag, int nt, const float* __restrict__ stf,
                                int A, int tile, int per_row, unsigned* __restrict__ map) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt || !(flag[t] & F_CAST)) return;
  bool doclip = P.num_clip_planes > 0 && !(flag[t] & F_NOCLIP);
  int l = blockIdx.y;
  const float* m = stf + 12 * l;
  int ox = (l % per_row) * tile, oy = (l / per_row) * tile;
  float px[3], py[3], pz[3], sx[3], sy[3], sz[3];
  for (int k = 0; k < 3; ++k) {
    int i = tri[3*t + k];
    float x = v[3*i], y = v[3*i+1], z = v[3*i+2];
    sx[k] = x; sy[k] = y; sz[k] = z;
    px[k] = (m[0]*x + m[1]*y + m[2]*z + m[3]) * A;
    py[k] = (m[4]*x + m[5]*y + m[6]*z + m[7]) * A;
    pz[k] =  m[8]*x + m[9]*y + m[10]*z + m[11];
  }
  float area = edge(px[0], py[0], px[1], py[1], px[2], py[2]);
  if (area == 0.f) return;
  int x0 = max(ox, (int)floorf(fminf(px[0], fminf(px[1], px[2]))));
  int x1 = min(ox + tile - 1, (int)ceilf(fmaxf(px[0], fmaxf(px[1], px[2]))));
  int y0 = max(oy, (int)floorf(fminf(py[0], fminf(py[1], py[2]))));
  int y1 = min(oy + tile - 1, (int)ceilf(fmaxf(py[0], fmaxf(py[1], py[2]))));
  float inv = 1.f / area;
  for (int y = y0; y <= y1; ++y) {
    float cy = y + 0.5f;
    for (int x = x0; x <= x1; ++x) {
      float cx = x + 0.5f;
      float w0 = edge(px[1], py[1], px[2], py[2], cx, cy) * inv;
      float w1 = edge(px[2], py[2], px[0], py[0], cx, cy) * inv;
      float w2 = 1.f - w0 - w1;
      if (w0 < 0.f || w1 < 0.f || w2 < 0.f) continue;
      if (doclip && clipped_scene(w0*sx[0] + w1*sx[1] + w2*sx[2], w0*sy[0] + w1*sy[1] + w2*sy[2],
                                  w0*sz[0] + w1*sz[1] + w2*sz[2])) continue;
      float d = fminf(fmaxf(w0*pz[0] + w1*pz[1] + w2*pz[2], 0.f), 1.f);
      atomicMin(&map[(size_t)y * A + x], __float_as_uint(d));
    }
  }
}

// GL sampler2DShadow, GL_LINEAR, COMPARE_REF_TO_TEXTURE/LEQUAL, border depth 1, D24 ref clamp.
__device__ __forceinline__ float shadow_lookup(const unsigned* __restrict__ map, int A, float s, float t, float ref) {
  ref = fminf(fmaxf(ref, 0.f), 1.f);
  float u = s * A - 0.5f, w = t * A - 0.5f;
  float fu = floorf(u), fw = floorf(w);
  int i0 = (int)fu, j0 = (int)fw; float a = u - fu, b = w - fw;
  float r = 0.f;
  for (int dj = 0; dj < 2; ++dj) for (int di = 0; di < 2; ++di) {
    int i = i0 + di, j = j0 + dj;
    float D = (i < 0 || j < 0 || i >= A || j >= A) ? 1.f : __uint_as_float(map[(size_t)j * A + i]);
    r += (di ? a : 1.f - a) * (dj ? b : 1.f - b) * (ref <= D ? 1.f : 0.f);
  }
  return r;
}

// ---- camera view ---------------------------------------------------------------------------
__global__ void k_transform(const float* __restrict__ v, const float* __restrict__ n,
                            float* __restrict__ vc, float* __restrict__ nc, int nv) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nv) return;
  const float* m = P.camera;                      // x_c = R^T (x - t)
  float x = v[3*i] - m[3], y = v[3*i+1] - m[7], z = v[3*i+2] - m[11];
  vc[3*i]   = m[0]*x + m[4]*y + m[8]*z;
  vc[3*i+1] = m[1]*x + m[5]*y + m[9]*z;
  vc[3*i+2] = m[2]*x + m[6]*y + m[10]*z;
  float a = n[3*i], b = n[3*i+1], c = n[3*i+2];
  nc[3*i]   = m[0]*a + m[4]*b + m[8]*c;
  nc[3*i+1] = m[1]*a + m[5]*b + m[9]*c;
  nc[3*i+2] = m[2]*a + m[6]*b + m[10]*c;
}

struct Proj { float sx, sy, cx, cy; int ortho; int ss; float spread; };
// Centre of supersample x (or y) in supersampled-pixel units, reproducing ChimeraX's jitter
// positions s0 + i/n (s0 = -0.5 + 0.5/n) scaled by `spread`. spread == 1 gives x + 0.5.
__device__ __forceinline__ float spos(int x, const Proj& pr) {
  if (pr.spread == 1.f || pr.ss <= 1) return x + 0.5f;
  int X = x / pr.ss, i = x - X * pr.ss;
  return pr.ss * (X + 0.5f + ((i + 0.5f) / pr.ss - 0.5f) * pr.spread);
}
__device__ __forceinline__ void project(const Proj& pr, f3 p, float& px, float& py) {
  if (pr.ortho) { px = pr.cx + p.x * pr.sx; py = pr.cy - p.y * pr.sy; }
  else { float iz = 1.0f / -p.z; px = pr.cx + p.x * iz * pr.sx; py = pr.cy - p.y * iz * pr.sy; }
}
__device__ __forceinline__ void pixel_ray(const Proj& pr, float px, float py, f3& o, f3& d) {
  if (pr.ortho) { o = mk((px - pr.cx) / pr.sx, -(py - pr.cy) / pr.sy, 0.f); d = mk(0.f, 0.f, -1.f); }
  else { o = mk(0.f, 0.f, 0.f); d = mk((px - pr.cx) / pr.sx, -(py - pr.cy) / pr.sy, -1.f); }
}

__global__ void k_clear(unsigned long long* vis, size_t npix) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < npix) vis[i] = ~0ull;
}

// Rasterise one (sub-)triangle a,b,c (camera coordinates, all at or beyond the near plane)
// into the visibility buffer, recording triangle id t.
__device__ void raster_tri(f3 a, f3 b, f3 c, unsigned t, const Proj& pr, int W, int H,
                           unsigned long long* vis, const unsigned long long* __restrict__ limit, bool doclip) {
  float ax, ay, bx, by, cx, cy;
  project(pr, a, ax, ay); project(pr, b, bx, by); project(pr, c, cx, cy);
  float area = edge(ax, ay, bx, by, cx, cy);
  if (area == 0.f) return;
  int pad = pr.spread == 1.f ? 0 : pr.ss;                      // sample centres may move < ss/2
  int x0 = max(0, (int)floorf(fminf(ax, fminf(bx, cx))) - pad);
  int x1 = min(W - 1, (int)ceilf(fmaxf(ax, fmaxf(bx, cx))) + pad);
  int y0 = max(0, (int)floorf(fminf(ay, fminf(by, cy))) - pad);
  int y1 = min(H - 1, (int)ceilf(fmaxf(ay, fmaxf(by, cy))) + pad);
  if (x0 > x1 || y0 > y1) return;
  float inv = 1.0f / area;
  float iza = 1.0f / -a.z, izb = 1.0f / -b.z, izc = 1.0f / -c.z;
  for (int y = y0; y <= y1; ++y) {
    float py = spos(y, pr);
    for (int x = x0; x <= x1; ++x) {
      float px = spos(x, pr);
      float w0 = edge(bx, by, cx, cy, px, py) * inv;
      float w1 = edge(cx, cy, ax, ay, px, py) * inv;
      float w2 = 1.0f - w0 - w1;
      if (w0 < 0.f || w1 < 0.f || w2 < 0.f) continue;
      float depth = pr.ortho ? -(w0*a.z + w1*b.z + w2*c.z) : 1.0f / (w0*iza + w1*izb + w2*izc);
      if (depth < P.near_clip * (1.f - 1e-6f)) continue;          // per-fragment near clip (GL)
      if (P.far_clip > P.near_clip && depth > P.far_clip * (1.f + 1e-6f)) continue;   // far clip (GL)
      if (doclip) {
        f3 o, d; pixel_ray(pr, px, py, o, d);
        f3 pc = pr.ortho ? mk(o.x, o.y, -depth) : mul(d, depth);   // d.z = -1
        if (clipped_camera(pc)) continue;
      }
      size_t pix = (size_t)y * W + x;
      if (limit) {
        unsigned long long L = limit[pix];
        if (L != ~0ull && depth > __uint_as_float((unsigned)(L >> 32))) continue;   // GL_LEQUAL
      }
      atomicMin(&vis[pix], ((unsigned long long)__float_as_uint(depth) << 32) | t);
    }
  }
}

// One thread per triangle. Triangles crossing the near plane are clipped (Sutherland-Hodgman)
// into a polygon of up to 4 vertices and rasterised as a fan; the sub-triangles keep the
// original id, so shading (exact ray/triangle intersection) is unaffected.
__global__ void k_raster(const float* __restrict__ vc, const int32_t* __restrict__ tri,
                         const uint8_t* __restrict__ flag, int nt, int want_transp,
                         Proj pr, int W, int H, unsigned long long* vis,
                         const unsigned long long* __restrict__ limit, int* nearclipped) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt) return;
  int f = flag[t];
  if (((f & F_TRANSP) != 0) != (want_transp != 0)) return;
  bool doclip = P.num_clip_planes > 0 && !(f & F_NOCLIP);
  f3 v[3];
  for (int k = 0; k < 3; ++k) { int i = tri[3*t + k]; v[k] = mk(vc[3*i], vc[3*i+1], vc[3*i+2]); }
  float nz = P.near_clip;
  float s[3]; int inside = 0;
  for (int k = 0; k < 3; ++k) { s[k] = -v[k].z - nz; inside += s[k] >= 0.f; }
  if (inside == 0) return;
  if (inside == 3) { raster_tri(v[0], v[1], v[2], (unsigned)t, pr, W, H, vis, limit, doclip); return; }
  if (nearclipped) atomicAdd(nearclipped, 1);
  f3 poly[4]; int np = 0;
  for (int k = 0; k < 3; ++k) {
    int k2 = (k + 1) % 3;
    if (s[k] >= 0.f) poly[np++] = v[k];
    if ((s[k] >= 0.f) != (s[k2] >= 0.f)) {
      float u = s[k] / (s[k] - s[k2]);
      f3 q = add(v[k], mul(sub(v[k2], v[k]), u));
      q.z = -nz;                                       // exactly on the near plane
      poly[np++] = q;
    }
  }
  for (int k = 1; k + 1 < np; ++k)
    raster_tri(poly[0], poly[k], poly[k + 1], (unsigned)t, pr, W, H, vis, limit, doclip);
}

// GL window depth (glDepthRange 0..1) of eye-space distance z for the given projection.
__device__ __forceinline__ float win_depth(float z, float n, float f, int ortho) {
  if (isinf(z)) return 1.f;
  float d = ortho ? (z - n) / (f - n) : (f / (f - n)) * (1.f - n / z);
  return fminf(fmaxf(d, 0.f), 1.f);
}

// GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA (rgb); GL_ONE, GL_ONE_MINUS_SRC_ALPHA (alpha)
__global__ void k_blend(float4* __restrict__ o, const float4* __restrict__ t, float* __restrict__ depth,
                        const float* __restrict__ tdepth, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float td = tdepth[i];
  if (isinf(td)) return;
  float4 a = o[i], b = t[i]; float s = b.w;
  o[i] = make_float4(s*b.x + (1.f-s)*a.x, s*b.y + (1.f-s)*a.y, s*b.z + (1.f-s)*a.z, s + (1.f-s)*a.w);
  depth[i] = fminf(depth[i], td);
}

__global__ void k_resolve(const float4* __restrict__ in, int W, int H, int ss, uint8_t* __restrict__ rgba) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  int w = W / ss, h = H / ss;
  if (x >= w || y >= h) return;
  float4 acc = make_float4(0, 0, 0, 0);
  for (int j = 0; j < ss; ++j) for (int i = 0; i < ss; ++i) {
    float4 c = in[(size_t)(y*ss + j) * W + (x*ss + i)];
    acc.x += c.x; acc.y += c.y; acc.z += c.z; acc.w += c.w;
  }
  float k = 255.f / (ss * ss);
  size_t o = 4 * ((size_t)y * w + x);
  rgba[o] = (uint8_t)fminf(acc.x * k + 0.5f, 255.f); rgba[o+1] = (uint8_t)fminf(acc.y * k + 0.5f, 255.f);
  rgba[o+2] = (uint8_t)fminf(acc.z * k + 0.5f, 255.f); rgba[o+3] = (uint8_t)fminf(acc.w * k + 0.5f, 255.f);
}

__global__ void k_depth_range(const float* __restrict__ depth, size_t n, unsigned* dmin, unsigned* dmax, int* count) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float d = depth[i];
  if (isinf(d)) return;
  atomicMin(dmin, __float_as_uint(d)); atomicMax(dmax, __float_as_uint(d)); atomicAdd(count, 1);
}
