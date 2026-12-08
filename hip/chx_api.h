// SPDX-License-Identifier: MIT
// ChimeraX-ROCm. Copyright (c) 2026 Robert A. Edwards. Original code; see LICENSES/MIT.txt.
//
// C API types shared by the HIP renderer and its Python (ctypes) wrapper, src/renderer.py.
#pragma once
#include <cstdint>

// Per-triangle flag bits (from ChimeraX per-drawing attributes)
#define F_CAST      1   // casts shadows (Drawing.casts_shadows, opaque)
#define F_TRANSP    2   // transparent pass (alpha < 0.99)
#define F_UNLIT     4   // Drawing.use_lighting == False
#define F_NOSHADOW  8   // Drawing.accept_shadow == False
#define F_NOMS     16   // Drawing.accept_multishadow == False
#define F_NODC     32   // Drawing.allow_depth_cue == False
#define F_NOCLIP   64   // Drawing.allow_clipping == False

extern "C" {

// Directions in camera coordinates (camera looks down -z, +y up), pointing FROM the light.
struct ChxParams {
  int32_t width, height, supersample, orthographic;
  float camera[12];           // camera -> scene, 3x4 row-major [R | t]
  float field_of_view;        // horizontal, degrees (perspective)
  float ortho_width;          // scene units across the image width (orthographic)
  float background[4];
  float key_dir[3], key_color[3], key_intensity;
  float fill_dir[3], fill_color[3], fill_intensity;
  float ambient_color[3], ambient_intensity;
  float diffuse_reflectivity, specular_reflectivity, specular_exponent, ambient_reflectivity;
  int32_t depth_cue; float depth_cue_start, depth_cue_end, depth_cue_color[3];
  int32_t silhouettes; float silhouette_thickness, silhouette_color[4], silhouette_depth_jump;
  float near_clip, far_clip;  // View.near_far_distances; fragments nearer than near_clip or (when
                              // far_clip > near_clip) farther than far_clip are clipped, as in GL
  int32_t num_clip_planes;    // ChimeraX ClipPlane.opengl_vec4() in scene coordinates:
  float clip_planes[8][4];    //   a point x is kept where n.x + w >= 0
  float sample_spread;        // supersample positions span this fraction of a pixel (0 or 1: whole
                              // pixel). ChimeraX's ortho() adds the jitter unscaled to NDC x, so its
                              // orthographic subsamples span only half a pixel (0.5); frustum() spans 1.
  int32_t ortho_parallel_view; // 0 (ChimeraX): view vector normalize(eye-space position) in every
                              // projection, as fragmentShader.txt; 1: parallel (0,0,-1) for orthographic
};

// Shadow transforms (stf) map SCENE coordinates to (s, t, depth) of the whole map, without the
// depth bias (subtracted at lookup, like ChimeraX's translation((0.5, 0.5, -bias))).
struct ChxShadow {
  int32_t key_enabled, key_size; float key_bias; float key_stf[12];
  int32_t ms_count, ms_atlas; float ms_bias;
  const float* ms_stf;        // ms_count * 12
  const float* ms_dir;        // ms_count * 3, camera coordinates, direction the light travels
  uint64_t key_cache_id;      // nonzero: reuse the key map if rendered with the same id
  uint64_t ms_cache_id;       // nonzero: reuse the multishadow atlas if rendered with the same id
};

struct ChxMesh {
  const float* vertices; const float* normals; const uint8_t* vertex_colors;  // vertex_colors may be NULL
  const int32_t* triangles; int32_t nv, nt;
  int32_t ninst; const float* instances;      // ninst * 12, 3x4 row-major scene placements
  const uint8_t* instance_colors;             // ninst * 4 (used when vertex_colors is NULL)
  int32_t cast_shadows;                       // 0 no, 1 opaque triangles, 2 also transparent ones
  int32_t flags;                              // F_UNLIT | F_NOSHADOW | F_NOMS | F_NODC | F_NOCLIP
};

struct ChxTimings {           // milliseconds (hipEvents)
  float upload, transform, clear, raster, shade, silhouette, resolve, download, total;
  float expand, shadow;
  float depth_min, depth_max;
  int32_t covered_pixels;
  int32_t near_clipped_triangles;   // triangles that crossed the near plane (clipped, not dropped)
  int32_t shadow_maps_reused;       // bit 0 key map, bit 1 multishadow atlas
};

}
