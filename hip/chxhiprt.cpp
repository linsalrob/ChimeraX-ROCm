// SPDX-License-Identifier: MIT
// ChimeraX-ROCm. Copyright (c) 2026 Robert A. Edwards. Original code; see LICENSES/MIT.txt.
//
// The ChimeraX-compatible lighting used by this renderer is in chimerax_shading_rt.h
// (LGPL-2.1-only); the compiled libchxhiprt.so is therefore a combined work distributed under
// LGPL-2.1-only. See docs/LICENSING_AUDIT.md.
//
// chxhiprt: comparison renderer using AMD HIP RT (software BVH traversal on gfx90a).
// Same scene/camera/lighting inputs as chxhip (flat arrays + ChxParams); visibility for the key
// shadow and the multishadow ambient term is computed with exact shadow rays instead of shadow maps.
// Output: float RGBA per supersample (resolved on the host) + timings.
#include <hip/hip_runtime.h>
#include <hiprt/hiprt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <chrono>

static char g_err[1024] = "";
#define HIPCHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { snprintf(g_err, sizeof(g_err), "%s: %s", #x, hipGetErrorString(e_)); return -1; } } while (0)
#define RTCHK(x) do { hiprtError e_ = (x); if (e_ != hiprtSuccess) { snprintf(g_err, sizeof(g_err), "%s: hiprtError %d", #x, (int)e_); return -1; } } while (0)

extern "C" {
// Must match chxhip.py ChxParams layout.
struct ChxParams {
  int32_t width, height, supersample, orthographic;
  float camera[12]; float field_of_view, ortho_width; float background[4];
  float key_dir[3], key_color[3], key_intensity;
  float fill_dir[3], fill_color[3], fill_intensity;
  float ambient_color[3], ambient_intensity;
  float diffuse_reflectivity, specular_reflectivity, specular_exponent, ambient_reflectivity;
  int32_t depth_cue; float depth_cue_start, depth_cue_end, depth_cue_color[3];
  int32_t silhouettes; float silhouette_thickness, silhouette_color[4], silhouette_depth_jump;
  float near_clip, far_clip;
  int32_t num_clip_planes; float clip_planes[8][4];
  float sample_spread; int32_t ortho_parallel_view;
};
struct HrtTimings { float context_ms, compile_ms, build_ms, trace_ms, total_ms; int32_t rays_per_sample; };
}

// Kernel source compiled at run time by hiprtc through hiprtBuildTraceKernels.
static const char* kPrologue = R"KERNEL(
#include <hiprt/hiprt_device.h>
struct KP {
  int W, H, ortho; float sx, sy, cx, cy;
  float cam[12];
  float bg[4];
  float key_dir[3], kd[3], ks[3], fill_dir[3], fd[3], amb[3], spec_exp;
  int key_shadow; int ms_count; float eps;
  int depth_cue; float dc_start, dc_end, dc_col[3];
  float near_clip, far_clip;
};
__device__ inline float3 mk3(float a, float b, float c) { return make_float3(a, b, c); }
__device__ inline float dot3(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ inline float3 nrm(float3 a) { float l = sqrtf(dot3(a, a)); return l > 0 ? a * (1.f / l) : a; }
// camera -> scene rotation / point
__device__ inline float3 c2s_vec(const float* m, float3 v) {
  return mk3(m[0]*v.x + m[1]*v.y + m[2]*v.z, m[4]*v.x + m[5]*v.y + m[6]*v.z, m[8]*v.x + m[9]*v.y + m[10]*v.z); }
__device__ inline float3 s2c_vec(const float* m, float3 v) {
  return mk3(m[0]*v.x + m[4]*v.y + m[8]*v.z, m[1]*v.x + m[5]*v.y + m[9]*v.z, m[2]*v.x + m[6]*v.y + m[10]*v.z); }

__device__ inline bool occluded(hiprtGeometry geom, float3 o, float3 d) {
  hiprtRay r; r.origin = o; r.direction = d; r.minT = 0.f; r.maxT = 1e30f;
  hiprtGeomTraversalAnyHit tr(geom, r);
  return tr.getNextHit().hasHit();
}

)KERNEL";

#include "chimerax_shading_rt.h"

static const char* kKernel = R"KERNEL(
extern "C" __global__ void ShadeKernel(hiprtGeometry geom, KP p, const float* __restrict__ V, const float* __restrict__ N,
    const unsigned char* __restrict__ C, const unsigned* __restrict__ T,
    const float* __restrict__ ms_dir_cam, float4* __restrict__ out) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= p.W || y >= p.H) return;
  float px = (x + 0.5f - p.cx) / p.sx, py = -(y + 0.5f - p.cy) / p.sy;
  float3 oc, dc;                                   // camera coords
  if (p.ortho) { oc = mk3(px, py, 0.f); dc = mk3(0.f, 0.f, -1.f); } else { oc = mk3(0.f, 0.f, 0.f); dc = nrm(mk3(px, py, -1.f)); }
  hiprtRay ray;
  ray.origin = c2s_vec(p.cam, oc) + mk3(p.cam[3], p.cam[7], p.cam[11]);
  ray.direction = c2s_vec(p.cam, dc);
  // Near/far planes as in GL: eye-space depth along -z is t * -dc.z (dc normalised), so hits
  // nearer than near_clip or farther than far_clip are not seen (the next hit behind is).
  float dz = -dc.z;
  ray.minT = p.near_clip > 0.f ? p.near_clip / dz : 0.f;
  ray.maxT = p.far_clip > p.near_clip ? p.far_clip / dz : 1e30f;
  hiprtGeomTraversalClosest tr(geom, ray);
  hiprtHit hit = tr.getNextHit();
  size_t pix = (size_t)y * p.W + x;
  if (!hit.hasHit()) { out[pix] = make_float4(p.bg[0], p.bg[1], p.bg[2], p.bg[3]); return; }
  unsigned i0 = T[3*hit.primID], i1 = T[3*hit.primID+1], i2 = T[3*hit.primID+2];
  float u = hit.uv.x, v = hit.uv.y, w = 1.f - u - v;
  float3 n0 = mk3(N[3*i0], N[3*i0+1], N[3*i0+2]), n1 = mk3(N[3*i1], N[3*i1+1], N[3*i1+2]), n2 = mk3(N[3*i2], N[3*i2+1], N[3*i2+2]);
  float3 ns = nrm(n0 * w + n1 * u + n2 * v);                 // scene coords
  float3 n = s2c_vec(p.cam, ns);
  float3 posc = oc + dc * hit.t;
  float3 v1 = nrm(posc);                       // ChimeraX: normalize(eye-space position), any projection
  // two-sided lighting by triangle winding (gl_FrontFacing), as in the rasteriser
  float3 va = mk3(V[3*i0], V[3*i0+1], V[3*i0+2]), vb = mk3(V[3*i1], V[3*i1+1], V[3*i1+2]), vcc = mk3(V[3*i2], V[3*i2+1], V[3*i2+2]);
  float3 e1 = vb - va, e2 = vcc - va;
  float3 g = mk3(e1.y*e2.z - e1.z*e2.y, e1.z*e2.x - e1.x*e2.z, e1.x*e2.y - e1.y*e2.x);
  if (dot3(g, ray.direction) > 0.f) { n = n * -1.f; ns = ns * -1.f; }
  float cr = (w*C[4*i0] + u*C[4*i1] + v*C[4*i2]) / 255.f, cg = (w*C[4*i0+1] + u*C[4*i1+1] + v*C[4*i2+1]) / 255.f;
  float cb = (w*C[4*i0+2] + u*C[4*i1+2] + v*C[4*i2+2]) / 255.f, ca = (w*C[4*i0+3] + u*C[4*i1+3] + v*C[4*i2+3]) / 255.f;
  float3 ps = ray.origin + ray.direction * hit.t + ns * p.eps;      // offset along the normal
  float4 c4 = chx_rt_shade(geom, p, n, v1, ps, posc, cr, cg, cb, ca, ms_dir_cam);
  out[pix] = c4;
}
)KERNEL";

static const std::string kSource = std::string(kPrologue) + kChimeraxRtShading + kKernel;

struct KP {
  int W, H, ortho; float sx, sy, cx, cy;
  float cam[12];
  float bg[4];
  float key_dir[3], kd[3], ks[3], fill_dir[3], fd[3], amb[3], spec_exp;
  int key_shadow; int ms_count; float eps;
  int depth_cue; float dc_start, dc_end, dc_col[3];
  float near_clip, far_clip;
};

extern "C" {
const char* hrt_last_error() { return g_err; }

// out: (W*ss)*(H*ss) float4. ms_dir_cam: ms_count*3 (camera coords, direction light travels).
// include_dir: directory containing hiprt/hiprt_device.h etc. (the HIPRT source tree).
int hrt_render(const float* verts, const float* normals, const uint8_t* colors, const uint32_t* tris, int nv, int nt,
               const ChxParams* prm, int key_shadow, int ms_count, const float* ms_dir_cam, float eps,
               const char* include_dir, float* out, HrtTimings* tm) {
  using clk = std::chrono::high_resolution_clock;
  auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<float, std::milli>(b - a).count(); };
  auto t0 = clk::now();
  const ChxParams& p = *prm;
  int ss = p.supersample < 1 ? 1 : p.supersample;
  if (p.width < 1 || p.height < 1 || (int64_t)p.width * ss > 65535 || (int64_t)p.height * ss > 65535 ||
      (int64_t)p.width * ss * p.height * ss > INT32_MAX) {
    snprintf(g_err, sizeof(g_err), "invalid image size %dx%d with supersample %d", p.width, p.height, ss);
    return -1;
  }
  int W = p.width * ss, H = p.height * ss;
  HIPCHK(hipInit(0)); HIPCHK(hipSetDevice(0));
  hipDevice_t dev; HIPCHK(hipDeviceGet(&dev, 0));
  // Everything acquired below is released by R's destructor on every return path, success or error,
  // so a failed render (or a retry after one) does not leak GPU memory, events or contexts.
  struct Res {
    hipDevice_t dev; bool ctx_retained = false;
    hiprtContext rt = nullptr; hiprtGeometry geom = nullptr;
    std::vector<void*> mem; std::vector<hipEvent_t> ev;
    ~Res() {
      if (geom) (void)hiprtDestroyGeometry(rt, geom);
      if (rt) (void)hiprtDestroyContext(rt);
      for (void* m : mem) (void)hipFree(m);
      for (hipEvent_t e : ev) (void)hipEventDestroy(e);
      if (ctx_retained) (void)hipDevicePrimaryCtxRelease(dev);
    }
  } R; R.dev = dev;
  auto dmalloc = [&R](auto** p, size_t n) { hipError_t e = hipMalloc((void**)p, n ? n : 4); if (e == hipSuccess) R.mem.push_back((void*)*p); return e; };
  auto evcreate = [&R](hipEvent_t* e) { hipError_t r = hipEventCreate(e); if (r == hipSuccess) R.ev.push_back(*e); return r; };
  hipCtx_t ctx; HIPCHK(hipDevicePrimaryCtxRetain(&ctx, dev)); R.ctx_retained = true;
  if (!ctx) { snprintf(g_err, sizeof(g_err), "null HIP context"); return -1; }
  hiprtContextCreationInput ci{}; ci.ctxt = (hiprtApiCtx)ctx; ci.device = (hiprtApiDevice)dev; ci.deviceType = hiprtDeviceAMD;
  RTCHK(hiprtCreateContext(HIPRT_API_VERSION, ci, R.rt));
  hiprtContext rt = R.rt;
  RTCHK(hiprtSetLogLevel(rt, hiprtLogLevelError));
  // Persistent kernel cache (the first hiprtc compile of the trace and BVH kernels takes ~40 s).
  if (const char* cd = getenv("CHIMERAX_ROCM_HIPRT_CACHE")) RTCHK(hiprtSetCacheDirPath(rt, cd));
  auto t1 = clk::now();

  // Compile the trace kernel (cached by HIPRT on disk after the first time).
  std::string inc = std::string("-I") + include_dir;
  const char* opts[] = {inc.c_str(), "-ffast-math", "-std=c++17"};
  const char* fname = "ShadeKernel";
  hiprtApiFunction func;
  RTCHK(hiprtBuildTraceKernels(rt, 1, &fname, kSource.c_str(), "chxhiprt_kernel.cpp", 0, nullptr, nullptr, 3, opts,
                               0, 1, nullptr, &func, nullptr, true));  // numGeomTypes must be 0 without custom functions: HIPRT 3.2.0 segfaults otherwise (GPUOpen-LibrariesAndSDKs/HIPRT#75)
  auto t2 = clk::now();

  // Upload geometry and build the BVH.
  float *dV, *dN, *dms; uint8_t* dC; uint32_t* dT; float4* dout;
  HIPCHK(dmalloc(&dV, 12 * (size_t)nv)); HIPCHK(dmalloc(&dN, 12 * (size_t)nv)); HIPCHK(dmalloc(&dC, 4 * (size_t)nv));
  HIPCHK(dmalloc(&dT, 12 * (size_t)nt)); HIPCHK(dmalloc(&dms, 12 * (size_t)(ms_count + 1)));
  HIPCHK(dmalloc(&dout, 16 * (size_t)W * H));
  HIPCHK(hipMemcpy(dV, verts, 12 * (size_t)nv, hipMemcpyHostToDevice)); HIPCHK(hipMemcpy(dN, normals, 12 * (size_t)nv, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(dC, colors, 4 * (size_t)nv, hipMemcpyHostToDevice)); HIPCHK(hipMemcpy(dT, tris, 12 * (size_t)nt, hipMemcpyHostToDevice));
  if (ms_count) HIPCHK(hipMemcpy(dms, ms_dir_cam, 12 * (size_t)ms_count, hipMemcpyHostToDevice));
  hiprtTriangleMeshPrimitive mesh{};
  mesh.triangleCount = nt; mesh.triangleStride = 12; mesh.triangleIndices = dT;
  mesh.vertexCount = nv; mesh.vertexStride = 12; mesh.vertices = dV;
  hiprtGeometryBuildInput gi{}; gi.type = hiprtPrimitiveTypeTriangleMesh; gi.primitive.triangleMesh = mesh;
  hiprtBuildOptions bo; bo.buildFlags = hiprtBuildFlagBitPreferFastBuild;
  size_t tmpSize = 0; RTCHK(hiprtGetGeometryBuildTemporaryBufferSize(rt, gi, bo, tmpSize));
  void* tmp; HIPCHK(dmalloc(&tmp, tmpSize));
  RTCHK(hiprtCreateGeometry(rt, gi, bo, R.geom));
  hiprtGeometry geom = R.geom;
  RTCHK(hiprtBuildGeometry(rt, hiprtBuildOperationBuild, gi, bo, tmp, 0, geom));
  HIPCHK(hipDeviceSynchronize());
  auto t3 = clk::now();

  KP k{};
  k.W = W; k.H = H; k.ortho = p.orthographic; k.cx = 0.5f * W; k.cy = 0.5f * H;
  if (p.orthographic) k.sx = k.sy = W / p.ortho_width;
  else k.sx = k.sy = (0.5f * W) / tanf(0.5f * p.field_of_view * 3.14159265f / 180.f);
  memcpy(k.cam, p.camera, 48); memcpy(k.bg, p.background, 16);
  float kn = sqrtf(p.key_dir[0]*p.key_dir[0] + p.key_dir[1]*p.key_dir[1] + p.key_dir[2]*p.key_dir[2]);
  float fn = sqrtf(p.fill_dir[0]*p.fill_dir[0] + p.fill_dir[1]*p.fill_dir[1] + p.fill_dir[2]*p.fill_dir[2]);
  for (int i = 0; i < 3; ++i) {
    k.key_dir[i] = p.key_dir[i] / kn; k.fill_dir[i] = p.fill_dir[i] / fn;
    k.dc_col[i] = p.depth_cue_color[i];
  }
  chx_rt_light_products(p, k.kd, k.ks, k.fd, k.amb);     // chimerax_shading_rt.h (LGPL)
  k.spec_exp = p.specular_exponent; k.key_shadow = key_shadow; k.ms_count = ms_count; k.eps = eps;
  k.depth_cue = p.depth_cue; k.dc_start = p.depth_cue_start; k.dc_end = p.depth_cue_end;
  k.near_clip = p.near_clip; k.far_clip = p.far_clip;
  void* args[] = {&geom, &k, &dV, &dN, &dC, &dT, &dms, &dout};
  hipEvent_t e0, e1; HIPCHK(evcreate(&e0)); HIPCHK(evcreate(&e1));
  HIPCHK(hipEventRecord(e0));
  HIPCHK(hipModuleLaunchKernel((hipFunction_t)func, (W + 7) / 8, (H + 7) / 8, 1, 8, 8, 1, 0, 0, args, nullptr));
  HIPCHK(hipEventRecord(e1)); HIPCHK(hipEventSynchronize(e1));
  float trace_ms = 0; HIPCHK(hipEventElapsedTime(&trace_ms, e0, e1));
  HIPCHK(hipMemcpy(out, dout, 16 * (size_t)W * H, hipMemcpyDeviceToHost));
  auto t4 = clk::now();
  if (tm) { tm->context_ms = ms(t0, t1); tm->compile_ms = ms(t1, t2); tm->build_ms = ms(t2, t3); tm->trace_ms = trace_ms;
            tm->total_ms = ms(t0, t4); tm->rays_per_sample = 1 + (key_shadow ? 1 : 0) + ms_count; }
  // Destroy here to report teardown errors; clear R's handles first so a failure is not destroyed twice.
  R.geom = nullptr; RTCHK(hiprtDestroyGeometry(rt, geom));
  R.rt = nullptr; RTCHK(hiprtDestroyContext(rt));
  return 0;
}
}
