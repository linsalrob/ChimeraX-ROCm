// SPDX-License-Identifier: MIT
// ChimeraX-ROCm. Copyright (c) 2026 Robert A. Edwards. Original code; see LICENSES/MIT.txt.
//
// Generic shading model for the MIT-only build of the rasteriser (hipcc -DCHX_BASIC_SHADING).
// Same interface as chimerax_shading.h, written independently from textbook formulas:
// two-sided Lambert key + fill + ambient, key-light shadow map, linear fog, and outlines where the
// window depth of a 4-neighbour is nearer by more than the depth jump. No specular, no ambient
// occlusion. Images are NOT pixel-compatible with ChimeraX; use the default build for that.
#pragma once
#include "raster.h"

__device__ __forceinline__ float4 chx_shade_lit(f3 n, bool front, f3 pos, int ortho,
                                                float cr, float cg, float cb, float ca, int f,
                                                float sx, float sy, float sz,
                                                const unsigned* __restrict__ keymap, const unsigned* __restrict__ msmap,
                                                const float* __restrict__ ms_stf, const float* __restrict__ ms_dir) {
  (void)pos; (void)ortho; (void)msmap; (void)ms_stf; (void)ms_dir;
  if (!front) n = mul(n, -1.f);
  f3 key = norm(mk(P.key_dir[0], P.key_dir[1], P.key_dir[2]));     // direction the light travels
  f3 fill = norm(mk(P.fill_dir[0], P.fill_dir[1], P.fill_dir[2]));
  float lk = fmaxf(-dot(n, key), 0.f), lf = fmaxf(-dot(n, fill), 0.f);
  float vis = 1.f;
  if (SH.key_enabled && keymap && !(f & F_NOSHADOW)) {
    const float* m = SH.key_stf;
    vis = shadow_lookup(keymap, SH.key_size, m[0]*sx + m[1]*sy + m[2]*sz + m[3], m[4]*sx + m[5]*sy + m[6]*sz + m[7],
                        m[8]*sx + m[9]*sy + m[10]*sz + m[11] - SH.key_bias);
  }
  float lum[3];
  for (int i = 0; i < 3; ++i)
    lum[i] = P.diffuse_reflectivity * (P.key_intensity * P.key_color[i] * lk * vis + P.fill_intensity * P.fill_color[i] * lf)
           + P.ambient_reflectivity * P.ambient_intensity * P.ambient_color[i];
  return make_float4(cr * lum[0], cg * lum[1], cb * lum[2], ca);
}

__device__ __forceinline__ void chx_depth_cue(float& r, float& g, float& bl, float dpt) {
  float t = (dpt - P.depth_cue_start) / fmaxf(P.depth_cue_end - P.depth_cue_start, 1e-6f);
  t = fminf(fmaxf(t, 0.f), 1.f);                                     // 0 near .. 1 far
  r += (P.depth_cue_color[0] - r) * t; g += (P.depth_cue_color[1] - g) * t; bl += (P.depth_cue_color[2] - bl) * t;
}

__global__ void k_silhouette(const float* __restrict__ depth, float4* __restrict__ out,
                             int W, int H, float thick, float jump, int ortho, int stride) {
  (void)thick;
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  float d = win_depth(depth[(size_t)y * W + x], P.near_clip, P.far_clip, ortho);
  const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
  for (int k = 0; k < 4; ++k) {
    int xx = x + dx[k] * stride, yy = y + dy[k] * stride;
    if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
    if (d - win_depth(depth[(size_t)yy * W + xx], P.near_clip, P.far_clip, ortho) > jump) {
      out[(size_t)y * W + x] = make_float4(P.silhouette_color[0], P.silhouette_color[1],
                                           P.silhouette_color[2], P.silhouette_color[3]);
      return;
    }
  }
}
