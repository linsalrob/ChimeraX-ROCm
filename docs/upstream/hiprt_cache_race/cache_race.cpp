// SPDX-License-Identifier: MIT
// Minimal reproducer: concurrent first use of HIP RT with an empty kernel cache.
// Builds a BVH over a flat grid of triangles and traces one ray per grid cell straight at it:
// every ray must hit. Prints "hits H / N" and exits 0 if all hit, 1 if any miss, 2+ on an API error.
// Usage: ./cache_race [cache_dir [n]]   n x n grid cells (default 512); HIPRT_PATH = HIP RT source tree
#include <hip/hip_runtime.h>
#include <hiprt/hiprt.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define HIPCHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP error %d at line %d\n", (int)e_, __LINE__); return 2; } } while (0)
#define RTCHK(x) do { hiprtError e_ = (x); if (e_ != hiprtSuccess) { printf("HIP RT error %d at line %d\n", (int)e_, __LINE__); return 3; } } while (0)

static const char* kSrc = R"(
#include <hiprt/hiprt_device.h>
extern "C" __global__ void Trace(hiprtGeometry geom, int n, int* hit) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= n || y >= n) return;
  hiprtRay ray;
  ray.origin = {-1.f + (x + 0.5f) * 2.f / n, -1.f + (y + 0.5f) * 2.f / n, 0.f};
  ray.direction = {0.f, 0.f, 1.f};
  hiprtGeomTraversalClosest tr(geom, ray);
  hiprtHit h = tr.getNextHit();
  hit[y * n + x] = h.hasHit() ? 1 : 0;
}
)";

int main(int argc, char** argv) {
  const int n = argc > 2 ? atoi(argv[2]) : 512;       // n x n cells, 2 triangles each
  std::vector<float> V; std::vector<uint32_t> T;
  for (int j = 0; j <= n; ++j) for (int i = 0; i <= n; ++i) { V.push_back(-1.f + 2.f * i / n); V.push_back(-1.f + 2.f * j / n); V.push_back(1.f); }
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
    uint32_t a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
    T.insert(T.end(), {a, b, d, a, d, c});
  }
  HIPCHK(hipInit(0)); HIPCHK(hipSetDevice(0));
  hipDevice_t dev; HIPCHK(hipDeviceGet(&dev, 0));
  hipCtx_t ctx; HIPCHK(hipDevicePrimaryCtxRetain(&ctx, dev));
  hiprtContextCreationInput ci{}; ci.ctxt = (hiprtApiCtx)ctx; ci.device = (hiprtApiDevice)dev; ci.deviceType = hiprtDeviceAMD;
  hiprtContext rt; RTCHK(hiprtCreateContext(HIPRT_API_VERSION, ci, rt));
  if (argc > 1) RTCHK(hiprtSetCacheDirPath(rt, argv[1]));

  std::string inc = std::string("-I") + (getenv("HIPRT_PATH") ? getenv("HIPRT_PATH") : ".");
  const char* opts[] = {inc.c_str(), "-std=c++17"};
  const char* fname = "Trace";
  hiprtApiFunction func;
  RTCHK(hiprtBuildTraceKernels(rt, 1, &fname, kSrc, "cache_race_kernel.cpp", 0, nullptr, nullptr, 2, opts, 0, 1, nullptr, &func, nullptr, true));

  float* dV; uint32_t* dT; int* dHit;
  HIPCHK(hipMalloc(&dV, V.size() * 4)); HIPCHK(hipMalloc(&dT, T.size() * 4)); HIPCHK(hipMalloc(&dHit, (size_t)n * n * 4));
  HIPCHK(hipMemcpy(dV, V.data(), V.size() * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(dT, T.data(), T.size() * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemset(dHit, 0, (size_t)n * n * 4));
  hiprtTriangleMeshPrimitive mesh{};
  mesh.triangleCount = (uint32_t)(T.size() / 3); mesh.triangleStride = 12; mesh.triangleIndices = dT;
  mesh.vertexCount = (uint32_t)(V.size() / 3); mesh.vertexStride = 12; mesh.vertices = dV;
  hiprtGeometryBuildInput gi{}; gi.type = hiprtPrimitiveTypeTriangleMesh; gi.primitive.triangleMesh = mesh;
  hiprtBuildOptions bo; bo.buildFlags = hiprtBuildFlagBitPreferFastBuild;
  size_t tmpSize = 0; RTCHK(hiprtGetGeometryBuildTemporaryBufferSize(rt, gi, bo, tmpSize));
  void* tmp; HIPCHK(hipMalloc(&tmp, tmpSize ? tmpSize : 4));
  hiprtGeometry geom; RTCHK(hiprtCreateGeometry(rt, gi, bo, geom));
  RTCHK(hiprtBuildGeometry(rt, hiprtBuildOperationBuild, gi, bo, tmp, 0, geom));
  HIPCHK(hipDeviceSynchronize());

  int nn = n;
  void* args[] = {&geom, &nn, &dHit};
  HIPCHK(hipModuleLaunchKernel((hipFunction_t)func, (n + 7) / 8, (n + 7) / 8, 1, 8, 8, 1, 0, 0, args, nullptr));
  HIPCHK(hipDeviceSynchronize());
  std::vector<int> hit((size_t)n * n);
  HIPCHK(hipMemcpy(hit.data(), dHit, hit.size() * 4, hipMemcpyDeviceToHost));
  long hits = 0; for (int h : hit) hits += h;
  printf("hits %ld / %ld\n", hits, (long)n * n);
  RTCHK(hiprtDestroyGeometry(rt, geom)); RTCHK(hiprtDestroyContext(rt));
  return hits == (long)n * n ? 0 : 1;
}
