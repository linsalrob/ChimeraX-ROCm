// SPDX-License-Identifier: LGPL-2.1-only
// ChimeraX-ROCm. Copyright (c) 2026 Robert A. Edwards
//
// This file contains the parts of the HIP renderer translated from UCSF ChimeraX
// (RBVI/ChimeraX ce6f2b3, src/bundles/graphics/src/):
//   fragmentShader.txt lines 428-512 (lighting, multishadow, depth cue, transparency alpha)
//                                        -> chx_shade_lit, chx_depth_cue
//   fragmentShader.txt lines 81-95 (silhouette depth-jump test) -> k_silhouette
//   opengl.py lines 995-1033 (light colour products) -> chx_shade_lit
// Changes: 2026-12-08 translated from GLSL/Python into HIP C++ device functions evaluated per
// supersample on a visibility buffer; shadow-map lookups use raster.h. 2026-12-09 moved out of
// chxhip.hip into this file so that the rest of the renderer is separately licensed (MIT).
// Provenance: docs/LICENSING_AUDIT.md.
//
// The ChimeraX portions are distributed under the GNU Lesser General Public License version 2.1
// (LICENSES/LGPL-2.1-only.txt) and are accompanied by the following notice, as the upstream files require:
//
//   === UCSF ChimeraX Copyright ===
//   Copyright 2022 Regents of the University of California. All rights reserved.
//   The ChimeraX application is provided pursuant to the ChimeraX license
//   agreement, which covers academic and commercial uses. For more details, see
//   <https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html>
//
//   This particular file is part of the ChimeraX library. You can also
//   redistribute and/or modify it under the terms of the GNU Lesser General
//   Public License version 2.1 as published by the Free Software Foundation.
//   For more details, see
//   <https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html>
//
//   THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER
//   EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
//   OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. ADDITIONAL LIABILITY
//   LIMITATIONS ARE DESCRIBED IN THE GNU LESSER GENERAL PUBLIC LICENSE
//   VERSION 2.1
//
//   This notice must be embedded in or attached to all copies, including partial
//   copies, of the software or any revisions or derivations thereof.
//   === UCSF ChimeraX Copyright ===

#pragma once
#include "raster.h"

// Lit colour and alpha of one sample (fragmentShader.txt USE_LIGHTING branch).
//   n      interpolated unit normal, camera coordinates; front: GL gl_FrontFacing for the triangle
//   pos    eye-space position; sx, sy, sz: scene position (for shadow-map coordinates)
//   c*     interpolated vertex colour; f: per-triangle flag bits (F_NOSHADOW, F_NOMS)
__device__ __forceinline__ float4 chx_shade_lit(f3 n, bool front, f3 pos, int ortho,
                                                float cr, float cg, float cb, float ca, int f,
                                                float sx, float sy, float sz,
                                                const unsigned* __restrict__ keymap, const unsigned* __restrict__ msmap,
                                                const float* __restrict__ ms_stf, const float* __restrict__ ms_dir) {
  // ChimeraX: v1 = normalize(v), v = eye-space position, in every projection (also orthographic)
  f3 v1 = (ortho && P.ortho_parallel_view) ? mk(0.f, 0.f, -1.f) : norm(pos);
  // N1 = N * (gl_FrontFacing ? 1 : -1)
  if (!front) n = mul(n, -1.f);
  f3 Lk = norm(mk(P.key_dir[0], P.key_dir[1], P.key_dir[2]));
  f3 Lf = norm(mk(P.fill_dir[0], P.fill_dir[1], P.fill_dir[2]));
  float kdiff = fmaxf(-dot(n, Lk), 0.f), fdiff = fmaxf(-dot(n, Lf), 0.f);
  f3 R = norm(sub(Lk, mul(n, 2.f * dot(n, Lk))));            // reflect(Lk, N1)
  float spec = powf(fmaxf(-dot(R, v1), 0.f), P.specular_exponent);
  float shadow = 1.f, mshadow = 1.f;
  if (SH.key_enabled && !(f & F_NOSHADOW)) {
    const float* k = SH.key_stf;
    shadow = shadow_lookup(keymap, SH.key_size, k[0]*sx + k[1]*sy + k[2]*sz + k[3],
                           k[4]*sx + k[5]*sy + k[6]*sz + k[7], k[8]*sx + k[9]*sy + k[10]*sz + k[11] - SH.key_bias);
  }
  if (SH.ms_count > 0 && !(f & F_NOMS)) {
    float acc = 0.f;
    for (int l = 0; l < SH.ms_count; ++l) {
      const float* k = ms_stf + 12 * l;
      float dif = fmaxf(-(n.x*ms_dir[3*l] + n.y*ms_dir[3*l+1] + n.z*ms_dir[3*l+2]), 0.f);
      if (dif == 0.f) continue;
      acc += dif * shadow_lookup(msmap, SH.ms_atlas, k[0]*sx + k[1]*sy + k[2]*sz + k[3],
                                 k[4]*sx + k[5]*sy + k[6]*sz + k[7],
                                 k[8]*sx + k[9]*sy + k[10]*sz + k[11] - SH.ms_bias);
    }
    mshadow = acc / (0.25f * SH.ms_count);
  }
  float dk = P.key_intensity * P.diffuse_reflectivity * kdiff * shadow;
  float df = P.fill_intensity * P.diffuse_reflectivity * fdiff;
  float am = P.ambient_intensity * P.ambient_reflectivity * mshadow;
  float s = P.key_intensity * P.specular_reflectivity * spec * shadow;
  float r  = cr * (dk*P.key_color[0] + df*P.fill_color[0] + am*P.ambient_color[0]) + s * P.key_color[0];
  float g  = cg * (dk*P.key_color[1] + df*P.fill_color[1] + am*P.ambient_color[1]) + s * P.key_color[1];
  float bl = cb * (dk*P.key_color[2] + df*P.fill_color[2] + am*P.ambient_color[2]) + s * P.key_color[2];
  float cosv = fmaxf(fabsf(dot(v1, n)), 0.01f);              // view-dependent transparency
  float aa = ca >= 1.f ? 1.f : 1.f - powf(fmaxf(1.f - ca, 0.f), 1.f / cosv);
  return make_float4(r, g, bl, aa);
}

// Depth cue (fragmentShader.txt USE_DEPTH_CUE); dpt = eye distance -v.z.
__device__ __forceinline__ void chx_depth_cue(float& r, float& g, float& bl, float dpt) {
  float dim = fminf(fmaxf((P.depth_cue_end - dpt) / fmaxf(P.depth_cue_end - P.depth_cue_start, 1e-6f), 0.f), 1.f);
  r = P.depth_cue_color[0] + (r - P.depth_cue_color[0]) * dim;
  g = P.depth_cue_color[1] + (g - P.depth_cue_color[1]) * dim;
  bl = P.depth_cue_color[2] + (bl - P.depth_cue_color[2]) * dim;
}

// Silhouettes (fragmentShader.txt silhouette pass) on GL window depth; neighbours are taken on
// the pixel's supersample lattice (stride = supersample), i.e. within one of ChimeraX's
// jittered final-resolution images, so `thick` is in final-image pixels.
__global__ void k_silhouette(const float* __restrict__ depth, float4* __restrict__ out,
                             int W, int H, float thick, float jump, int ortho, int stride) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  float n = P.near_clip, f = P.far_clip;
  float nf = ortho ? 1.f : n / f, nf1 = 1.f - nf;
  float d0 = win_depth(depth[(size_t)y * W + x], n, f, ortho), ds = d0;
  int r = (int)thick; float r2 = thick * thick;
  for (int j = -r; j <= r; ++j)
    for (int i = -r; i <= r; ++i) {
      if (i*i + j*j > r2 || (i == 0 && j == 0)) continue;
      int xx = x + i * stride, yy = y + j * stride;
      if (xx < 0) xx = x % stride;
      if (yy < 0) yy = y % stride;
      if (xx >= W) xx = x % stride + ((W - 1 - x % stride) / stride) * stride;
      if (yy >= H) yy = y % stride + ((H - 1 - y % stride) / stride) * stride;
      ds = fminf(ds, win_depth(depth[(size_t)yy * W + xx], n, f, ortho));
    }
  if (nf * (d0 - ds) < jump * (1.f - nf1 * ds) * (1.f - nf1 * d0)) return;
  out[(size_t)y * W + x] = make_float4(P.silhouette_color[0], P.silhouette_color[1],
                                       P.silhouette_color[2], P.silhouette_color[3]);
}
