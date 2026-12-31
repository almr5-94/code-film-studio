// Structures shared by the C++ host, the CUDA device program and Python (film/core.py).
// Every field is a 4-byte float or int, so the Python dtypes match byte for byte.
#pragma once
#include <cstdint>

struct Material {
  int   kind;            // which procedural surface (see surfaces.h)
  float rough, metal, spec;
  float base[3];  float transl;    // share of diffuse light that passes through (fins, leaves, cloth)
  float base2[3]; float trans;     // 1 = clear dielectric (glass, water, ice)
  float emit[3];  float ior;
  float u[8];                      // free knobs read by the procedural surface
};
struct InstanceIn { float m[12]; int mesh; int mat; int mask; int pad; float user[4]; };
struct Light { float p[3]; float r; float c[3]; float pad; };

struct SceneIn {
  float cam_o[3], cam_x[3], cam_y[3], cam_z[3];  // cam_z looks forward
  float tan_half, aspect, lens, focus;
  float sun_d[3], sun_c[3]; float sun_size;      // direction TOWARDS the sun
  float zenith[3], horizon[3], ground[3];
  float glow, clouds, time;
  int   bg_mode;                                 // 0 sky, 1 dark-field microscope, 2 studio
  float bg0[3], bg1[3];
  float ring;                                    // strength of the dark-field ring light
  int   water;                                   // 0 none, 1 there is a sea
  float sea_z, sea_tile, sea_amp, sea_foam;
  float sig_a[3], sig_s[3]; float hg;
  float caustic, ray_gain, fog_gain, caustic_tile;
  int   n_lights, max_bounce; float clamp_; int vol_steps;
  float haze, stars;                             // dry air: share of light lost per metre; brightness of the night sky
  Light lights[8];
};

struct MeshDev { uint64_t pos, nrm, rest, idx; };
struct InstDev { int mesh, mat; float user[4]; int pad[2]; };
struct Params {
  uint64_t accum, albedo, normal;                // float4 images
  int w, h, spp, first;
  uint64_t seed;
  uint64_t handle, mesh, inst, mats;
  uint64_t tex_caustic, tex_sea;
  SceneIn s;
};
