// SPDX-License-Identifier: MIT
// ChimeraX-ROCm. Copyright (c) 2026 Robert A. Edwards. Original code; see LICENSES/MIT.txt.
//
// chxhip: compute-only renderer for ChimeraX scenes on AMD GPUs (HIP). No OpenGL/EGL/Vulkan.
//
// Pipeline (all on the GPU):
//   expand      instances -> world-space vertices/normals/colours, per-triangle flags  (raster.h)
//   shadow      key-light shadow map and multishadow atlas (depth-only orthographic raster)
//   transform   scene -> camera coordinates
//   raster      one thread per triangle (clipped against the near plane into <= 2 sub-triangles
//               and per fragment against clip planes); 64-bit atomicMin of (depth<<32 | tri)
//               into a visibility buffer. Opaque layer, then the nearest transparent layer.
//   shade       one thread per pixel: exact ray/triangle barycentrics and interpolation (here),
//               lighting model from the shading header
//   silhouette  depth-jump outlines (shading header)
//   blend       single-layer transparency (before/after silhouettes as View._draw_scene)
//   resolve     box filter supersampling -> RGBA8
//
// Licensing: this file, chx_api.h, raster.h and basic_shading.h are MIT. The ChimeraX-compatible
// lighting, depth cue and silhouettes are in chimerax_shading.h, translated from UCSF ChimeraX
// and distributed under LGPL-2.1-only. The default build includes chimerax_shading.h, so the
// compiled libchxhip.so is a combined work distributed under LGPL-2.1-only. Building with
// -DCHX_BASIC_SHADING uses basic_shading.h instead and gives an MIT-only library (a generic
// rasteriser; NOT pixel-compatible with ChimeraX). See docs/LICENSING_AUDIT.md.
//
// C API (ctypes friendly): chx_scene_create / chx_scene_set_meshes / chx_scene_render /
// chx_scene_destroy, the one-shot chx_render_meshes / chx_render, chx_visibility (testing),
// chx_device_info, chx_last_error, chx_shading_model.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <climits>

#define HIPCHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  snprintf(g_err, sizeof(g_err), "%s:%d %s: %s", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
  return -1; } } while (0)

static char g_err[512] = "";

#include "raster.h"
#ifdef CHX_BASIC_SHADING
#include "basic_shading.h"
#else
#include "chimerax_shading.h"
#endif

__global__ void k_shade(const unsigned long long* __restrict__ vis, const float* __restrict__ vc,
                        const float* __restrict__ nc, const uint8_t* __restrict__ col,
                        const int32_t* __restrict__ tri, const uint8_t* __restrict__ flag,
                        Proj pr, int W, int H, float4* __restrict__ out, float* __restrict__ depth,
                        const unsigned* __restrict__ keymap, const unsigned* __restrict__ msmap,
                        const float* __restrict__ ms_stf, const float* __restrict__ ms_dir, int layer) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  size_t p = (size_t)y * W + x;
  unsigned long long key = vis[p];
  if (key == ~0ull) {
    out[p] = layer ? make_float4(0.f, 0.f, 0.f, 0.f)
                   : make_float4(P.background[0], P.background[1], P.background[2], P.background[3]);
    depth[p] = INFINITY; return;
  }
  int t = (int)(key & 0xffffffffu);
  int f = flag[t];
  int i0 = tri[3*t], i1 = tri[3*t+1], i2 = tri[3*t+2];
  f3 a = mk(vc[3*i0], vc[3*i0+1], vc[3*i0+2]);
  f3 b = mk(vc[3*i1], vc[3*i1+1], vc[3*i1+2]);
  f3 c = mk(vc[3*i2], vc[3*i2+1], vc[3*i2+2]);
  f3 o, d; pixel_ray(pr, spos(x, pr), spos(y, pr), o, d);
  f3 e1 = sub(b, a), e2 = sub(c, a), pv = cross(d, e2);
  float det = dot(e1, pv), u = 0.f, v = 0.f;
  if (fabsf(det) > 1e-20f) {
    float id = 1.0f / det; f3 tv = sub(o, a);
    u = dot(tv, pv) * id; f3 qv = cross(tv, e1); v = dot(d, qv) * id;
  }
  u = fminf(fmaxf(u, 0.f), 1.f); v = fminf(fmaxf(v, 0.f), 1.f - u);
  float w = 1.f - u - v;
  f3 pos = add(add(mul(a, w), mul(b, u)), mul(c, v));
  float cr = (w*col[4*i0]   + u*col[4*i1]   + v*col[4*i2])   * (1.f/255.f);
  float cg = (w*col[4*i0+1] + u*col[4*i1+1] + v*col[4*i2+1]) * (1.f/255.f);
  float cb = (w*col[4*i0+2] + u*col[4*i1+2] + v*col[4*i2+2]) * (1.f/255.f);
  float ca = (w*col[4*i0+3] + u*col[4*i1+3] + v*col[4*i2+3]) * (1.f/255.f);
  float r, g, bl, aa = ca;
  if (f & F_UNLIT) {                                          // shader without USE_LIGHTING
    r = cr; g = cg; bl = cb;
  } else {
    f3 n = norm(add(add(mul(mk(nc[3*i0], nc[3*i0+1], nc[3*i0+2]), w),
                        mul(mk(nc[3*i1], nc[3*i1+1], nc[3*i1+2]), u)),
                        mul(mk(nc[3*i2], nc[3*i2+1], nc[3*i2+2]), v)));
    // GL gl_FrontFacing: counter-clockwise in window coordinates (GL default), i.e. the geometric
    // normal cross(b-a, c-a) points towards the eye. Not the interpolated normal: the two differ
    // on thin ribbon edges, which showed up as dark/bright slivers.
    f3 gnorm = cross(e1, e2);
    bool front = pr.ortho ? (gnorm.z > 0.f) : (dot(gnorm, a) < 0.f);
    const float* M = P.camera;
    float sx = M[0]*pos.x + M[1]*pos.y + M[2]*pos.z + M[3];
    float sy = M[4]*pos.x + M[5]*pos.y + M[6]*pos.z + M[7];
    float sz = M[8]*pos.x + M[9]*pos.y + M[10]*pos.z + M[11];
    float4 lit = chx_shade_lit(n, front, pos, pr.ortho, cr, cg, cb, ca, f, sx, sy, sz, keymap, msmap, ms_stf, ms_dir);
    r = lit.x; g = lit.y; bl = lit.z; aa = lit.w;
  }
  float dpt = __uint_as_float((unsigned)(key >> 32));
  if (P.depth_cue && !(f & F_NODC)) chx_depth_cue(r, g, bl, dpt);
  out[p] = make_float4(fminf(r, 1.f), fminf(g, 1.f), fminf(bl, 1.f), aa);
  depth[p] = dpt;
}

// ---- host side -----------------------------------------------------------------------------
template <class T> static hipError_t dalloc(T** p, size_t bytes) { return hipMalloc((void**)p, bytes ? bytes : 4); }
static void dfree(void* p) { if (p) (void)hipFree(p); }

struct Scene {
  float *v = nullptr, *n = nullptr; uint8_t* c = nullptr; int32_t* t = nullptr; uint8_t* flag = nullptr;
  int nv = 0, nt = 0; bool any_transp = false;
  unsigned* keymap = nullptr; int key_size = 0; uint64_t key_id = 0;
  unsigned* msmap = nullptr; int ms_atlas = 0; uint64_t ms_id = 0;
  void free_geometry() { dfree(v); dfree(n); dfree(c); dfree(t); dfree(flag); v = n = nullptr; c = flag = nullptr; t = nullptr; nv = nt = 0; }
  ~Scene() { free_geometry(); dfree(keymap); dfree(msmap); }
};

struct Scratch {                          // per-render temporaries, freed on scope exit
  std::vector<void*> ptrs; std::vector<hipEvent_t> evs;
  template <class T> hipError_t alloc(T** p, size_t bytes) {
    hipError_t e = dalloc(p, bytes); if (e == hipSuccess) ptrs.push_back(*p); return e; }
  ~Scratch() { for (void* p : ptrs) dfree(p); for (auto e : evs) (void)hipEventDestroy(e); }
};

extern "C" {

const char* chx_last_error() { return g_err; }
const char* chx_shading_model() {
#ifdef CHX_BASIC_SHADING
  return "basic (MIT-only build; not ChimeraX-compatible)";
#else
  return "chimerax";
#endif
}

int chx_device_info(char* buf, int len) {
  int n = 0; HIPCHK(hipGetDeviceCount(&n));
  if (n < 1) { snprintf(g_err, sizeof(g_err), "no HIP devices"); return -1; }
  hipDeviceProp_t pr; HIPCHK(hipGetDeviceProperties(&pr, 0));
  int rv = 0; (void)hipRuntimeGetVersion(&rv);
  snprintf(buf, len, "devices=%d name=%s arch=%s CUs=%d mem=%.1fGB pciBus=%02x hip_runtime=%d",
           n, pr.name, pr.gcnArchName, pr.multiProcessorCount, pr.totalGlobalMem / 1e9, pr.pciBusID, rv);
  return 0;
}

void* chx_scene_create() { g_err[0] = 0; return new Scene(); }
void chx_scene_destroy(void* s) { delete (Scene*)s; }

// Upload and expand meshes; replaces any previous geometry and invalidates cached shadow maps.
int chx_scene_set_meshes(void* sp, const ChxMesh* meshes, int nmesh, float* upload_ms, float* expand_ms) {
  g_err[0] = 0;
  Scene& S = *(Scene*)sp;
  S.free_geometry(); S.key_id = S.ms_id = 0;
  if (nmesh < 0 || (nmesh > 0 && !meshes)) { snprintf(g_err, sizeof(g_err), "invalid mesh list"); return -1; }
  // Validate on the host: an out-of-range index or missing array would make a kernel read out of
  // bounds, and a GPU memory fault aborts the whole process. (renderer.py checks too.)
  for (int m = 0; m < nmesh; ++m) {
    const ChxMesh& M = meshes[m];
    if (M.nv < 0 || M.nt < 0 || M.ninst < 0 || (M.nv && (!M.vertices || !M.normals)) || (M.nt && !M.triangles)
        || (M.ninst && !M.instances) || (!M.vertex_colors && M.ninst && !M.instance_colors)) {
      snprintf(g_err, sizeof(g_err), "mesh %d: invalid counts or missing arrays", m); return -1;
    }
    for (long long i = 0; i < 3LL * M.nt; ++i)
      if (M.triangles[i] < 0 || M.triangles[i] >= M.nv) {
        snprintf(g_err, sizeof(g_err), "mesh %d: triangle index %d outside 0..%d", m, M.triangles[i], M.nv - 1); return -1;
      }
  }
  long long nvt = 0, ntt = 0;
  for (int m = 0; m < nmesh; ++m) { nvt += (long long)meshes[m].nv * meshes[m].ninst; ntt += (long long)meshes[m].nt * meshes[m].ninst; }
  if (nvt > INT32_MAX - 1024 || ntt > INT32_MAX - 1024) { snprintf(g_err, sizeof(g_err), "scene too large (%lld vertices, %lld triangles)", nvt, ntt); return -1; }
  Scratch X; hipEvent_t e0, e1, e2;
  HIPCHK(hipEventCreate(&e0)); X.evs.push_back(e0); HIPCHK(hipEventCreate(&e1)); X.evs.push_back(e1);
  HIPCHK(hipEventCreate(&e2)); X.evs.push_back(e2);
  HIPCHK(hipEventRecord(e0));
  S.nv = (int)nvt; S.nt = (int)ntt;
  HIPCHK(dalloc(&S.v, 12 * (size_t)S.nv)); HIPCHK(dalloc(&S.n, 12 * (size_t)S.nv)); HIPCHK(dalloc(&S.c, 4 * (size_t)S.nv));
  HIPCHK(dalloc(&S.t, 12 * (size_t)S.nt)); HIPCHK(dalloc(&S.flag, (size_t)S.nt));
  S.any_transp = false;
  struct Up { float *v, *n, *inst; uint8_t *vc, *ic; int32_t* t; };
  std::vector<Up> up(nmesh);
  for (int m = 0; m < nmesh; ++m) {
    const ChxMesh& M = meshes[m]; Up& u = up[m];
    const uint8_t* c = M.vertex_colors ? M.vertex_colors : M.instance_colors;
    size_t nc = M.vertex_colors ? (size_t)M.nv : (size_t)M.ninst;
    for (size_t i = 0; i < nc && !S.any_transp; ++i) if (c[4*i+3] < 253) S.any_transp = true;
    HIPCHK(X.alloc(&u.v, 12 * (size_t)M.nv)); HIPCHK(X.alloc(&u.n, 12 * (size_t)M.nv));
    HIPCHK(X.alloc(&u.t, 12 * (size_t)M.nt)); HIPCHK(X.alloc(&u.inst, 48 * (size_t)M.ninst));
    HIPCHK(hipMemcpy(u.v, M.vertices, 12 * (size_t)M.nv, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(u.n, M.normals, 12 * (size_t)M.nv, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(u.t, M.triangles, 12 * (size_t)M.nt, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(u.inst, M.instances, 48 * (size_t)M.ninst, hipMemcpyHostToDevice));
    u.vc = u.ic = nullptr;
    if (M.vertex_colors) { HIPCHK(X.alloc(&u.vc, 4 * (size_t)M.nv)); HIPCHK(hipMemcpy(u.vc, M.vertex_colors, 4 * (size_t)M.nv, hipMemcpyHostToDevice)); }
    else { HIPCHK(X.alloc(&u.ic, 4 * (size_t)M.ninst)); HIPCHK(hipMemcpy(u.ic, M.instance_colors, 4 * (size_t)M.ninst, hipMemcpyHostToDevice)); }
  }
  HIPCHK(hipEventRecord(e1));
  long long vb = 0, tb = 0;
  for (int m = 0; m < nmesh; ++m) {
    const ChxMesh& M = meshes[m]; Up& u = up[m];
    long long nvi = (long long)M.nv * M.ninst, nti = (long long)M.nt * M.ninst;
    if (nvi == 0) continue;
    hipLaunchKernelGGL(k_expand_verts, dim3((unsigned)((nvi + 255) / 256)), dim3(256), 0, 0, u.v, u.n, u.vc, M.nv,
                       u.inst, u.ic, M.ninst, S.v + 3 * vb, S.n + 3 * vb, S.c + 4 * vb);
    HIPCHK(hipGetLastError());
    if (nti) hipLaunchKernelGGL(k_expand_tris, dim3((unsigned)((nti + 255) / 256)), dim3(256), 0, 0, u.t, M.nt, M.nv,
                                M.ninst, (int)vb, M.cast_shadows, M.flags, S.c, S.t + 3 * tb, S.flag + tb);
    HIPCHK(hipGetLastError());
    vb += nvi; tb += nti;
  }
  HIPCHK(hipEventRecord(e2)); HIPCHK(hipEventSynchronize(e2));
  if (upload_ms) HIPCHK(hipEventElapsedTime(upload_ms, e0, e1));
  if (expand_ms) HIPCHK(hipEventElapsedTime(expand_ms, e1, e2));
  return 0;
}

// Reject sizes whose supersampled pixel count would overflow the 32-bit arithmetic in the kernels.
static int check_size(int w, int h, int ss) {
  int64_t W = (int64_t)w * ss, H = (int64_t)h * ss;
  if (w < 1 || h < 1 || ss < 1 || W > 65535 || H > 65535 || W * H > INT32_MAX) {
    snprintf(g_err, sizeof(g_err), "invalid image size %dx%d with supersample %d", w, h, ss);
    return -1;
  }
  return 0;
}

// Render the scene. sh may be NULL. out_rgba: width*height*4, row 0 = top.
int chx_scene_render(void* sp, const ChxParams* prm, const ChxShadow* sh, uint8_t* out_rgba, ChxTimings* tm) {
  g_err[0] = 0;
  Scene& S = *(Scene*)sp;
  Scratch X;
  ChxParams p = *prm;
  if (p.num_clip_planes < 0 || p.num_clip_planes > 8) { snprintf(g_err, sizeof(g_err), "at most 8 clip planes"); return -1; }
  int ss = p.supersample < 1 ? 1 : p.supersample;
  if (check_size(p.width, p.height, ss)) return -1;
  int W = p.width * ss, H = p.height * ss;
  size_t npix = (size_t)W * H;
  const int NEV = 10; hipEvent_t ev[NEV];
  for (int i = 0; i < NEV; ++i) { HIPCHK(hipEventCreate(&ev[i])); X.evs.push_back(ev[i]); }
  HIPCHK(hipEventRecord(ev[0]));
  int nv = S.nv, nt = S.nt;
  if (sh && sh->ms_count > 65535) { snprintf(g_err, sizeof(g_err), "multishadow count %d exceeds 65535", sh->ms_count); return -1; }
  {   // fail early with a clear message instead of a mid-render allocation failure
    size_t need = npix * (8 + 16 + 4) * (S.any_transp ? 2 : 1) + 24 * (size_t)nv + 4 * (size_t)p.width * p.height;
    size_t freeb = 0, totalb = 0;
    if (hipMemGetInfo(&freeb, &totalb) == hipSuccess && need > freeb) {
      snprintf(g_err, sizeof(g_err), "image %dx%d supersample %d needs %.1f GB of GPU memory, %.1f GB free",
               p.width, p.height, ss, need / 1e9, freeb / 1e9);
      return -1;
    }
  }
  float *dvc, *dnc, *ddepth; uint8_t* drgba; unsigned long long* dvis; float4* dcol;
  unsigned *dmin, *dmax; int *dcount, *dnear;
  HIPCHK(X.alloc(&dvc, 12 * (size_t)nv)); HIPCHK(X.alloc(&dnc, 12 * (size_t)nv));
  HIPCHK(X.alloc(&dvis, 8 * npix)); HIPCHK(X.alloc(&dcol, sizeof(float4) * npix));
  HIPCHK(X.alloc(&ddepth, 4 * npix)); HIPCHK(X.alloc(&drgba, 4 * (size_t)p.width * p.height));
  HIPCHK(X.alloc(&dmin, 4)); HIPCHK(X.alloc(&dmax, 4)); HIPCHK(X.alloc(&dcount, 4)); HIPCHK(X.alloc(&dnear, 4));
  HIPCHK(hipMemcpyToSymbol(HIP_SYMBOL(P), &p, sizeof(p)));
  // clip planes to camera coordinates: x = R x_c + t  =>  n.x + w = (R^T n).x_c + (n.t + w)
  float clipc[8][4] = {};
  for (int i = 0; i < p.num_clip_planes; ++i) {
    const float* m = p.camera; const float* q = p.clip_planes[i];
    clipc[i][0] = m[0]*q[0] + m[4]*q[1] + m[8]*q[2];
    clipc[i][1] = m[1]*q[0] + m[5]*q[1] + m[9]*q[2];
    clipc[i][2] = m[2]*q[0] + m[6]*q[1] + m[10]*q[2];
    clipc[i][3] = q[0]*m[3] + q[1]*m[7] + q[2]*m[11] + q[3];
  }
  HIPCHK(hipMemcpyToSymbol(HIP_SYMBOL(CLIPC), clipc, sizeof(clipc)));
  ShadowConst shc = {};
  float *dms_stf = nullptr, *dms_dir = nullptr;
  if (sh) {
    shc.key_enabled = sh->key_enabled; shc.key_size = sh->key_size; shc.key_bias = sh->key_bias;
    memcpy(shc.key_stf, sh->key_stf, sizeof(shc.key_stf));
    shc.ms_count = sh->ms_count; shc.ms_atlas = sh->ms_atlas; shc.ms_bias = sh->ms_bias;
  }
  HIPCHK(hipMemcpyToSymbol(HIP_SYMBOL(SH), &shc, sizeof(shc)));
  HIPCHK(X.alloc(&dms_stf, 48 * (size_t)(shc.ms_count + 1))); HIPCHK(X.alloc(&dms_dir, 12 * (size_t)(shc.ms_count + 1)));
  if (shc.ms_count) {
    HIPCHK(hipMemcpy(dms_stf, sh->ms_stf, 48 * (size_t)shc.ms_count, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dms_dir, sh->ms_dir, 12 * (size_t)shc.ms_count, hipMemcpyHostToDevice));
  }
  unsigned big = 0x7f800000u, zero = 0; int izero = 0;
  HIPCHK(hipMemcpy(dmin, &big, 4, hipMemcpyHostToDevice)); HIPCHK(hipMemcpy(dmax, &zero, 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(dcount, &izero, 4, hipMemcpyHostToDevice)); HIPCHK(hipMemcpy(dnear, &izero, 4, hipMemcpyHostToDevice));
  HIPCHK(hipEventRecord(ev[1]));

  // ---- shadow maps (cached by id)
  int reused = 0;
  if (shc.key_enabled) {
    if (S.key_size != shc.key_size) { dfree(S.keymap); S.keymap = nullptr; S.key_id = 0; }
    if (!S.keymap) { HIPCHK(dalloc(&S.keymap, 4 * (size_t)shc.key_size * shc.key_size)); S.key_size = shc.key_size; }
    if (sh->key_cache_id && sh->key_cache_id == S.key_id) reused |= 1;
    else {
      size_t n2 = (size_t)shc.key_size * shc.key_size;
      hipLaunchKernelGGL(k_fill_u32, dim3((unsigned)((n2 + 255) / 256)), dim3(256), 0, 0, S.keymap, n2, 0x3f800000u);
      float* dks; HIPCHK(X.alloc(&dks, 48)); HIPCHK(hipMemcpy(dks, sh->key_stf, 48, hipMemcpyHostToDevice));
      if (nt) hipLaunchKernelGGL(k_shadow_raster, dim3((nt + 127) / 128, 1), dim3(128), 0, 0, S.v, S.t, S.flag, nt, dks,
                                 shc.key_size, shc.key_size, 1, S.keymap);
      HIPCHK(hipGetLastError());
      S.key_id = sh->key_cache_id;
    }
  }
  if (shc.ms_count) {
    if (S.ms_atlas != shc.ms_atlas) { dfree(S.msmap); S.msmap = nullptr; S.ms_id = 0; }
    if (!S.msmap) { HIPCHK(dalloc(&S.msmap, 4 * (size_t)shc.ms_atlas * shc.ms_atlas)); S.ms_atlas = shc.ms_atlas; }
    if (sh->ms_cache_id && sh->ms_cache_id == S.ms_id) reused |= 2;
    else {
      size_t n2 = (size_t)shc.ms_atlas * shc.ms_atlas;
      int per_row = (int)ceil(sqrt((double)shc.ms_count)), tile = shc.ms_atlas / per_row;
      hipLaunchKernelGGL(k_fill_u32, dim3((unsigned)((n2 + 255) / 256)), dim3(256), 0, 0, S.msmap, n2, 0x3f800000u);
      if (nt) hipLaunchKernelGGL(k_shadow_raster, dim3((nt + 127) / 128, shc.ms_count), dim3(128), 0, 0, S.v, S.t, S.flag, nt,
                                 dms_stf, shc.ms_atlas, tile, per_row, S.msmap);
      HIPCHK(hipGetLastError());
      S.ms_id = sh->ms_cache_id;
    }
  }
  HIPCHK(hipEventRecord(ev[2]));

  // ---- camera view
  Proj pr;
  pr.ortho = p.orthographic; pr.cx = 0.5f * W; pr.cy = 0.5f * H;
  pr.ss = ss; pr.spread = (p.sample_spread > 0.f && p.sample_spread < 1.f) ? p.sample_spread : 1.f;
  if (p.orthographic) pr.sx = pr.sy = W / p.ortho_width;
  else pr.sx = pr.sy = (0.5f * W) / tanf(0.5f * p.field_of_view * (float)M_PI / 180.f);
  if (nv) hipLaunchKernelGGL(k_transform, dim3((nv + 255) / 256), dim3(256), 0, 0, S.v, S.n, dvc, dnc, nv);
  HIPCHK(hipGetLastError()); HIPCHK(hipEventRecord(ev[3]));
  hipLaunchKernelGGL(k_clear, dim3((unsigned)((npix + 255) / 256)), dim3(256), 0, 0, dvis, npix);
  if (nt) hipLaunchKernelGGL(k_raster, dim3((nt + 127) / 128), dim3(128), 0, 0, dvc, S.t, S.flag, nt, 0,
                             pr, W, H, dvis, (const unsigned long long*)nullptr, dnear);
  HIPCHK(hipGetLastError());
  unsigned long long* dvisT = nullptr; float4* dcolT = nullptr; float* ddepthT = nullptr;
  if (S.any_transp) {
    HIPCHK(X.alloc(&dvisT, 8 * npix)); HIPCHK(X.alloc(&dcolT, sizeof(float4) * npix)); HIPCHK(X.alloc(&ddepthT, 4 * npix));
    hipLaunchKernelGGL(k_clear, dim3((unsigned)((npix + 255) / 256)), dim3(256), 0, 0, dvisT, npix);
    hipLaunchKernelGGL(k_raster, dim3((nt + 127) / 128), dim3(128), 0, 0, dvc, S.t, S.flag, nt, 1,
                       pr, W, H, dvisT, (const unsigned long long*)dvis, dnear);
    HIPCHK(hipGetLastError());
  }
  HIPCHK(hipEventRecord(ev[4]));
  dim3 b2(16, 16), g2((W + 15) / 16, (H + 15) / 16);
  hipLaunchKernelGGL(k_shade, g2, b2, 0, 0, dvis, dvc, dnc, S.c, S.t, S.flag, pr, W, H, dcol, ddepth,
                     S.keymap, S.msmap, dms_stf, dms_dir, 0);
  HIPCHK(hipGetLastError());
  if (S.any_transp) {
    hipLaunchKernelGGL(k_shade, g2, b2, 0, 0, dvisT, dvc, dnc, S.c, S.t, S.flag, pr, W, H, dcolT, ddepthT,
                       S.keymap, S.msmap, dms_stf, dms_dir, 1);
    HIPCHK(hipGetLastError());
  }
  hipLaunchKernelGGL(k_depth_range, dim3((unsigned)((npix + 255) / 256)), dim3(256), 0, 0, ddepth, npix, dmin, dmax, dcount);
  HIPCHK(hipGetLastError()); HIPCHK(hipEventRecord(ev[5]));
  int hcount; HIPCHK(hipMemcpy(&hcount, dcount, 4, hipMemcpyDeviceToHost));
  float thick = p.silhouette_thickness;
  if (S.any_transp) {
    // View._draw_scene: opaque silhouettes behind transparent surfaces, blend, final silhouettes
    if (p.silhouettes && hcount > 0)
      hipLaunchKernelGGL(k_silhouette, g2, b2, 0, 0, ddepth, dcol, W, H, thick, p.silhouette_depth_jump, p.orthographic, ss);
    hipLaunchKernelGGL(k_blend, dim3((unsigned)((npix + 255) / 256)), dim3(256), 0, 0, dcol, dcolT, ddepth, ddepthT, npix);
    HIPCHK(hipGetLastError());
  }
  if (p.silhouettes && hcount > 0) {
    hipLaunchKernelGGL(k_silhouette, g2, b2, 0, 0, ddepth, dcol, W, H, thick, p.silhouette_depth_jump, p.orthographic, ss);
    HIPCHK(hipGetLastError());
  }
  HIPCHK(hipEventRecord(ev[6]));
  dim3 g3((p.width + 15) / 16, (p.height + 15) / 16);
  hipLaunchKernelGGL(k_resolve, g3, b2, 0, 0, dcol, W, H, ss, drgba);
  HIPCHK(hipGetLastError()); HIPCHK(hipEventRecord(ev[7]));
  HIPCHK(hipMemcpy(out_rgba, drgba, 4 * (size_t)p.width * p.height, hipMemcpyDeviceToHost));
  HIPCHK(hipEventRecord(ev[8])); HIPCHK(hipEventSynchronize(ev[8]));
  if (tm) {
    float u_, e_; u_ = tm->upload; e_ = tm->expand;           // keep values set by set_meshes
    memset(tm, 0, sizeof(*tm)); tm->upload = u_; tm->expand = e_;
    float setup;
    HIPCHK(hipEventElapsedTime(&setup, ev[0], ev[1]));
    tm->upload += setup;
    HIPCHK(hipEventElapsedTime(&tm->shadow, ev[1], ev[2]));
    HIPCHK(hipEventElapsedTime(&tm->transform, ev[2], ev[3]));
    HIPCHK(hipEventElapsedTime(&tm->raster, ev[3], ev[4]));
    HIPCHK(hipEventElapsedTime(&tm->shade, ev[4], ev[5]));
    HIPCHK(hipEventElapsedTime(&tm->silhouette, ev[5], ev[6]));
    HIPCHK(hipEventElapsedTime(&tm->resolve, ev[6], ev[7]));
    HIPCHK(hipEventElapsedTime(&tm->download, ev[7], ev[8]));
    HIPCHK(hipEventElapsedTime(&tm->total, ev[0], ev[8]));
    tm->total += tm->upload - setup + tm->expand;               // include geometry upload when done here
    unsigned hmin, hmax; HIPCHK(hipMemcpy(&hmin, dmin, 4, hipMemcpyDeviceToHost)); HIPCHK(hipMemcpy(&hmax, dmax, 4, hipMemcpyDeviceToHost));
    memcpy(&tm->depth_min, &hmin, 4); memcpy(&tm->depth_max, &hmax, 4);
    tm->covered_pixels = hcount;
    HIPCHK(hipMemcpy(&tm->near_clipped_triangles, dnear, 4, hipMemcpyDeviceToHost));
    tm->shadow_maps_reused = reused;
  }
  return 0;
}

// One-shot convenience: upload, render, free.
int chx_render_meshes(const ChxMesh* meshes, int nmesh, const ChxParams* prm, const ChxShadow* sh,
                      uint8_t* out_rgba, ChxTimings* tm) {
  Scene S; ChxTimings t{};
  if (chx_scene_set_meshes(&S, meshes, nmesh, &t.upload, &t.expand) != 0) return -1;
  ChxShadow s2; const ChxShadow* shp = nullptr;
  if (sh) { s2 = *sh; s2.key_cache_id = s2.ms_cache_id = 0; shp = &s2; }
  if (chx_scene_render(&S, prm, shp, out_rgba, &t) != 0) return -1;
  if (tm) *tm = t;
  return 0;
}

// Flat scene: one mesh, one identity instance, per-vertex colours.
int chx_render(const float* verts, const float* normals, const uint8_t* colors, const int32_t* tris,
               int nv, int nt, const ChxParams* prm, uint8_t* out_rgba, ChxTimings* tm) {
  static const float I[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  ChxMesh m = {verts, normals, colors, tris, nv, nt, 1, I, nullptr, 1, 0};
  return chx_render_meshes(&m, 1, prm, nullptr, out_rgba, tm);
}

// Testing: triangle id per pixel (no supersampling), -1 where nothing is visible.
int chx_visibility(const float* verts, const int32_t* tris, int nv, int nt, const ChxParams* prm, int32_t* out_ids) {
  g_err[0] = 0;
  static const float I[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  std::vector<uint8_t> white(4 * (size_t)nv, 255);
  ChxMesh m = {verts, verts, white.data(), tris, nv, nt, 1, I, nullptr, 0, 0};
  Scene S;
  if (chx_scene_set_meshes(&S, &m, 1, nullptr, nullptr) != 0) return -1;
  ChxParams p = *prm;
  if (check_size(p.width, p.height, 1)) return -1;
  int W = p.width, H = p.height; size_t npix = (size_t)W * H;
  HIPCHK(hipMemcpyToSymbol(HIP_SYMBOL(P), &p, sizeof(p)));
  Scratch X; float *dvc, *dnc; unsigned long long* dvis;
  HIPCHK(X.alloc(&dvc, 12 * (size_t)nv)); HIPCHK(X.alloc(&dnc, 12 * (size_t)nv)); HIPCHK(X.alloc(&dvis, 8 * npix));
  Proj pr; pr.ortho = p.orthographic; pr.cx = 0.5f * W; pr.cy = 0.5f * H; pr.ss = 1; pr.spread = 1.f;
  if (p.orthographic) pr.sx = pr.sy = W / p.ortho_width;
  else pr.sx = pr.sy = (0.5f * W) / tanf(0.5f * p.field_of_view * (float)M_PI / 180.f);
  hipLaunchKernelGGL(k_transform, dim3((nv + 255) / 256), dim3(256), 0, 0, S.v, S.n, dvc, dnc, nv);
  hipLaunchKernelGGL(k_clear, dim3((unsigned)((npix + 255) / 256)), dim3(256), 0, 0, dvis, npix);
  hipLaunchKernelGGL(k_raster, dim3((nt + 127) / 128), dim3(128), 0, 0, dvc, S.t, S.flag, nt, 0, pr, W, H, dvis,
                     (const unsigned long long*)nullptr, (int*)nullptr);
  HIPCHK(hipGetLastError());
  std::vector<unsigned long long> h(npix);
  HIPCHK(hipMemcpy(h.data(), dvis, 8 * npix, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < npix; ++i) out_ids[i] = h[i] == ~0ull ? -1 : (int32_t)(h[i] & 0xffffffffu);
  return 0;
}

}
