// SPDX-License-Identifier: LGPL-2.1-only
// ChimeraX-ROCm. Copyright (c) 2026 Robert A. Edwards
//
// This file contains the part of the optional HIP RT renderer translated from UCSF ChimeraX
// (RBVI/ChimeraX ce6f2b3, src/bundles/graphics/src/):
//   fragmentShader.txt lines 428-512 (lighting, multishadow ambient, depth cue) -> chx_rt_shade
//   opengl.py _light_shader_parameter_values 995-1033 (light colour products)
//     -> chx_rt_light_products
// Changes: 2026-12-08 translated from GLSL into HIP RT device code; shadow-map visibility replaced
// by shadow rays. 2026-12-09 moved out of chxhiprt.cpp into this file so that the rest of the HIP RT
// renderer is separately licensed (MIT). 2026-12-09 light colour products moved here from
// chxhiprt.cpp (host code). Provenance: docs/LICENSING_AUDIT.md.
//
// Distributed under the GNU Lesser General Public License version 2.1 (LICENSES/LGPL-2.1-only.txt)
// with the following notice, as the upstream file requires:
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

// Host code: per-channel light colour products used by chx_rt_shade (reflectivity * intensity * colour).
static inline void chx_rt_light_products(const ChxParams& p, float kd[3], float ks[3], float fd[3], float amb[3]) {
  for (int i = 0; i < 3; ++i) {
    kd[i] = p.diffuse_reflectivity * p.key_intensity * p.key_color[i];
    ks[i] = p.specular_reflectivity * p.key_intensity * p.key_color[i];
    fd[i] = p.diffuse_reflectivity * p.fill_intensity * p.fill_color[i];
    amb[i] = p.ambient_reflectivity * p.ambient_intensity * p.ambient_color[i];
  }
}

// Device source, compiled at run time by hiprtc together with chxhiprt.cpp's kernel source.
static const char* kChimeraxRtShading = R"KERNEL(
__device__ inline float4 chx_rt_shade(hiprtGeometry geom, const KP& p, float3 n, float3 v1, float3 ps, float3 posc,
                                      float cr, float cg, float cb, float ca, const float* __restrict__ ms_dir_cam) {
  float3 Lk = mk3(p.key_dir[0], p.key_dir[1], p.key_dir[2]), Lf = mk3(p.fill_dir[0], p.fill_dir[1], p.fill_dir[2]);
  float key = fmaxf(-dot3(n, Lk), 0.f), fill = fmaxf(-dot3(n, Lf), 0.f);
  float3 R = nrm(Lk - n * (2.f * dot3(n, Lk)));
  float spec = powf(fmaxf(-dot3(R, v1), 0.f), p.spec_exp);
  float shadow = 1.f, ms = 1.f;
  if (p.key_shadow && key > 0.f) shadow = occluded(geom, ps, c2s_vec(p.cam, Lk * -1.f)) ? 0.f : 1.f;
  if (p.ms_count > 0) {
    float acc = 0.f;
    for (int l = 0; l < p.ms_count; ++l) {
      float3 d = mk3(ms_dir_cam[3*l], ms_dir_cam[3*l+1], ms_dir_cam[3*l+2]);
      float dif = fmaxf(-dot3(n, d), 0.f);
      if (dif == 0.f) continue;
      if (!occluded(geom, ps, c2s_vec(p.cam, d * -1.f))) acc += dif;
    }
    ms = acc / (0.25f * p.ms_count);
  }
  float r = cr * (p.amb[0]*ms + p.kd[0]*key*shadow + p.fd[0]*fill) + p.ks[0]*spec*shadow;
  float g = cg * (p.amb[1]*ms + p.kd[1]*key*shadow + p.fd[1]*fill) + p.ks[1]*spec*shadow;
  float b = cb * (p.amb[2]*ms + p.kd[2]*key*shadow + p.fd[2]*fill) + p.ks[2]*spec*shadow;
  if (p.depth_cue) {
    float d = -posc.z, dim = fminf(fmaxf((p.dc_end - d) / (p.dc_end - p.dc_start), 0.f), 1.f);
    r = p.dc_col[0] + (r - p.dc_col[0]) * dim; g = p.dc_col[1] + (g - p.dc_col[1]) * dim; b = p.dc_col[2] + (b - p.dc_col[2]) * dim;
  }
  return make_float4(fminf(r, 1.f), fminf(g, 1.f), fminf(b, 1.f), ca);
}
)KERNEL";
