#pragma once

#include "gx.hpp"

#include <fmt/format.h>

#include <array>
#include <string>
#include <string_view>

namespace aurora::gx {
inline constexpr std::array<u32, GX_MAX_ITFORMAT> BumpShifts{0, 5, 4, 3};

// WGSL used by both the per-draw shaders and the ubershader. A draw can go through one in one pass and through the
// other in the next, so everything that decides where a vertex lands has to stay in here.
inline constexpr std::string_view SharedShaderSource = R"""(
struct Immediate {
    vtx_start: u32,
    current_pnmtx: u32,
    fog_range_base: u32,
    uber_config: u32,
    array_start0: vec4u,
    array_start1: vec4u,
    array_start2: vec4u,
};
var<immediate> imm: Immediate;
@group(0) @binding(0)
var<storage, read> vbuf: array<u32>;
@group(0) @binding(1)
var<storage, read> abuf: array<u32>;

fn bswap32(v: u32, le: bool) -> u32 {
  if (le) {
    return v;
  }
  return ((v & 0x000000FFu) << 24u) |
         ((v & 0x0000FF00u) << 8u) |
         ((v & 0x00FF0000u) >> 8u) |
         ((v & 0xFF000000u) >> 24u);
}

fn bswap16(v: u32, le: bool) -> u32 {
  return select(((v & 0xFFu) << 8u) | (v >> 8u), v, le);
}

fn load_word(p: ptr<storage, array<u32>>, word_idx: u32) -> u32 {
  // This guard is not expected to handle routine out-of-bounds accesses.
  // It appears to discourage some Adreno drivers/optimizers from storage buffer
  // optimizations that can cause visual artifacts, including vertex explosions
  // in Dusklight.
  if (word_idx < arrayLength(p)) {
    return p[word_idx];
  }
  return 0u;
}

fn load_u8(p: ptr<storage, array<u32>>, byte_off: u32) -> u32 {
  let word = load_word(p, byte_off / 4u);
  let shift = (byte_off & 3u) * 8u;
  return (word >> shift) & 0xFFu;
}

fn load_u32_raw(p: ptr<storage, array<u32>>, byte_off: u32) -> u32 {
  let word_idx = byte_off >> 2u;
  let sub = byte_off & 3u;
  let lo = load_word(p, word_idx);
  if (sub == 0u) {
    return lo;
  }
  let hi = load_word(p, word_idx + 1u);
  let shift = sub * 8u;
  return (lo >> shift) | (hi << (32u - shift));
}

fn load_u16(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> u32 {
  let word_idx = byte_off >> 2u;
  let sub = byte_off & 3u;
  let word = load_word(p, word_idx);
  if (sub <= 2u) {
    return bswap16(extractBits(word, sub * 8u, 16u), le);
  }
  let next = load_word(p, word_idx + 1u);
  let raw = extractBits(word, 24u, 8u) | (extractBits(next, 0u, 8u) << 8u);
  return bswap16(raw, le);
}

// Three bytes at offsets zero or one fit in one word; the next word may lie past the binding.
fn load_u24_raw(p: ptr<storage, array<u32>>, byte_off: u32) -> u32 {
  let word_idx = byte_off >> 2u;
  let sub = byte_off & 3u;
  let word = load_word(p, word_idx);
  if (sub <= 1u) {
    return (word >> (sub * 8u)) & 0x00FFFFFFu;
  }
  let next = load_word(p, word_idx + 1u);
  let shift = sub * 8u;
  return ((word >> shift) | (next << (32u - shift))) & 0x00FFFFFFu;
}

fn load_u24(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> u32 {
  let raw = load_u24_raw(p, byte_off);
  if (le) {
    return raw;
  }
  return ((raw & 0x0000FFu) << 16u) |
         (raw & 0x00FF00u) |
         ((raw & 0xFF0000u) >> 16u);
}

fn load_u32(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> u32 {
  return bswap32(load_u32_raw(p, byte_off), le);
}

fn load_f32(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> f32 {
  return bitcast<f32>(load_u32(p, byte_off, le));
}

fn raw_fetch_u8_1(p: ptr<storage, array<u32>>, byte_off: u32) -> u32 {
  return load_u8(p, byte_off);
}

fn raw_fetch_u8_2(p: ptr<storage, array<u32>>, byte_off: u32) -> vec2u {
  let word_idx = byte_off >> 2u;
  let sub = byte_off & 3u;
  let word = load_word(p, word_idx);
  if (sub <= 2u) {
    let shift = sub * 8u;
    return vec2u(
      extractBits(word, shift + 0u, 8u),
      extractBits(word, shift + 8u, 8u),
    );
  }
  let next = load_word(p, word_idx + 1u);
  return vec2u(
    extractBits(word, 24u, 8u),
    extractBits(next, 0u, 8u),
  );
}

fn raw_fetch_u8_3(p: ptr<storage, array<u32>>, byte_off: u32) -> vec3u {
  let raw = load_u24_raw(p, byte_off);
  return vec3u(
    extractBits(raw, 0u, 8u),
    extractBits(raw, 8u, 8u),
    extractBits(raw, 16u, 8u),
  );
}

fn raw_fetch_u8_4(p: ptr<storage, array<u32>>, byte_off: u32) -> vec4u {
  let raw = load_u32_raw(p, byte_off);
  return vec4u(
    extractBits(raw, 0u, 8u),
    extractBits(raw, 8u, 8u),
    extractBits(raw, 16u, 8u),
    extractBits(raw, 24u, 8u),
  );
}

fn raw_fetch_u16_1(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> u32 {
  return load_u16(p, byte_off, le);
}

fn raw_fetch_u16_2(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec2u {
  return vec2u(
    load_u16(p, byte_off + 0u, le),
    load_u16(p, byte_off + 2u, le),
  );
}

fn raw_fetch_u16_3(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec3u {
  return vec3u(
    load_u16(p, byte_off + 0u, le),
    load_u16(p, byte_off + 2u, le),
    load_u16(p, byte_off + 4u, le),
  );
}

fn raw_fetch_u16_4(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec4u {
  return vec4u(
    load_u16(p, byte_off + 0u, le),
    load_u16(p, byte_off + 2u, le),
    load_u16(p, byte_off + 4u, le),
    load_u16(p, byte_off + 6u, le),
  );
}

fn raw_fetch_f32_1(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> f32 {
  return load_f32(p, byte_off, le);
}

fn raw_fetch_f32_2(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec2f {
  return vec2f(
    load_f32(p, byte_off + 0u, le),
    load_f32(p, byte_off + 4u, le),
  );
}

fn raw_fetch_f32_3(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec3f {
  return vec3f(
    load_f32(p, byte_off + 0u, le),
    load_f32(p, byte_off + 4u, le),
    load_f32(p, byte_off + 8u, le),
  );
}

fn raw_fetch_f32_4(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec4f {
  return vec4f(
    load_f32(p, byte_off + 0u, le),
    load_f32(p, byte_off + 4u, le),
    load_f32(p, byte_off + 8u, le),
    load_f32(p, byte_off + 12u, le),
  );
}

// 2^-frac, exact on every driver whether or not frac is known at compile time
fn fixed_scale(frac: u32) -> f32 {
  return bitcast<f32>((127u - frac) << 23u);
}

fn fetch_u8_1(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> f32 {
  let v = raw_fetch_u8_1(p, byte_off);
  return f32(v) * fixed_scale(frac);
}

fn fetch_s8_1(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> f32 {
  let v = (bitcast<i32>(raw_fetch_u8_1(p, byte_off)) << 24) >> 24;
  return f32(v) * fixed_scale(frac);
}

fn fetch_u8_2(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec2f {
  let v = raw_fetch_u8_2(p, byte_off);
  return vec2f(v) * fixed_scale(frac);
}

fn fetch_s8_2(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec2f {
  let v = (bitcast<vec2i>(raw_fetch_u8_2(p, byte_off)) << vec2u(24u)) >> vec2u(24u);
  return vec2f(v) * fixed_scale(frac);
}

fn fetch_u8_3(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec3f {
  let v = raw_fetch_u8_3(p, byte_off);
  return vec3f(v) * fixed_scale(frac);
}

fn fetch_s8_3(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec3f {
  let v = (bitcast<vec3i>(raw_fetch_u8_3(p, byte_off)) << vec3u(24u)) >> vec3u(24u);
  return vec3f(v) * fixed_scale(frac);
}

fn fetch_u8_4(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec4f {
  let v = raw_fetch_u8_4(p, byte_off);
  return vec4f(v) * fixed_scale(frac);
}

fn fetch_s8_4(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec4f {
  let v = (bitcast<vec4i>(raw_fetch_u8_4(p, byte_off)) << vec4u(24u)) >> vec4u(24u);
  return vec4f(v) * fixed_scale(frac);
}

fn fetch_u16_1(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> f32 {
  let v = raw_fetch_u16_1(p, byte_off, le);
  return f32(v) * fixed_scale(frac);
}

fn fetch_s16_1(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> f32 {
  let v = bitcast<i32>(raw_fetch_u16_1(p, byte_off, le) << 16u) >> 16;
  return f32(v) * fixed_scale(frac);
}

fn fetch_u16_2(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec2f {
  let v = raw_fetch_u16_2(p, byte_off, le);
  return vec2f(v) * fixed_scale(frac);
}

fn fetch_s16_2(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec2f {
  let v = (bitcast<vec2i>(raw_fetch_u16_2(p, byte_off, le)) << vec2u(16u)) >> vec2u(16u);
  return vec2f(v) * fixed_scale(frac);
}

fn fetch_u16_3(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec3f {
  let v = raw_fetch_u16_3(p, byte_off, le);
  return vec3f(v) * fixed_scale(frac);
}

fn fetch_s16_3(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec3f {
  let v = (bitcast<vec3i>(raw_fetch_u16_3(p, byte_off, le)) << vec3u(16u)) >> vec3u(16u);
  return vec3f(v) * fixed_scale(frac);
}

fn fetch_u16_4(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec4f {
  let v = raw_fetch_u16_4(p, byte_off, le);
  return vec4f(v) * fixed_scale(frac);
}

fn fetch_s16_4(p: ptr<storage, array<u32>>, byte_off: u32, frac: u32, le: bool) -> vec4f {
  let v = (bitcast<vec4i>(raw_fetch_u16_4(p, byte_off, le)) << vec4u(16u)) >> vec4u(16u);
  return vec4f(v) * fixed_scale(frac);
}

fn fetch_f32_1(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> f32 {
  return raw_fetch_f32_1(p, byte_off, le);
}

fn fetch_f32_2(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec2f {
  return raw_fetch_f32_2(p, byte_off, le);
}

fn fetch_f32_3(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec3f {
  return raw_fetch_f32_3(p, byte_off, le);
}

fn fetch_f32_4(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec4f {
  return raw_fetch_f32_4(p, byte_off, le);
}

fn fetch_rgb565(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec4f {
  let v = load_u16(p, byte_off, le);
  return vec4f(
    f32((v >> 11u) & 0x1Fu) / f32(0x1Fu),
    f32((v >>  5u) & 0x3Fu) / f32(0x3Fu),
    f32((v >>  0u) & 0x1Fu) / f32(0x1Fu),
    1.0,
  );
}

fn fetch_rgb8(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec4f {
  let v = raw_fetch_u8_3(p, byte_off);
  return vec4f(f32(v.x), f32(v.y), f32(v.z), 255.0) / 255.0;
}

fn fetch_rgbx8(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec4f {
  let v = raw_fetch_u8_4(p, byte_off);
  return vec4f(f32(v.x), f32(v.y), f32(v.z), 255.0) / 255.0;
}

fn fetch_rgba4(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec4f {
  let v = load_u16(p, byte_off, le);
  return vec4f(
    f32((v >> 12u) & 0x0Fu) / f32(0x0Fu),
    f32((v >>  8u) & 0x0Fu) / f32(0x0Fu),
    f32((v >>  4u) & 0x0Fu) / f32(0x0Fu),
    f32((v >>  0u) & 0x0Fu) / f32(0x0Fu),
  );
}

fn fetch_rgba6(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec4f {
  let v = load_u24(p, byte_off, le);
  return vec4f(
    f32((v >> 18u) & 0x3Fu) / f32(0x3Fu),
    f32((v >> 12u) & 0x3Fu) / f32(0x3Fu),
    f32((v >>  6u) & 0x3Fu) / f32(0x3Fu),
    f32((v >>  0u) & 0x3Fu) / f32(0x3Fu),
  );
}

fn fetch_rgba8(p: ptr<storage, array<u32>>, byte_off: u32, le: bool) -> vec4f {
  let v = raw_fetch_u8_4(p, byte_off);
  return vec4f(v) / 255.0;
}

fn tev_channels(v: vec4f) -> vec4i {
  return vec4i(round(v * 255.0));
}

// reduced indirect formats store bump alpha below the coordinate bits.
fn tev_bump_alpha(value: f32, shift: u32, normalized: bool) -> i32 {
  let bump = (u32(value) << shift) & 248u;
  return i32(select(bump, bump | (bump >> 5u), normalized));
}

fn tev_compare_input(v: vec3i, op: u32) -> vec3i {
  switch ((op >> 1u) & 3u) {
    case 0u { return vec3i(v.r); }
    case 1u { return vec3i(v.r | (v.g << 8u)); }
    case 2u { return vec3i(v.r | (v.g << 8u) | (v.b << 16u)); }
    default { return v; }
  }
}

fn tev_compare(a: vec3i, b: vec3i, op: u32) -> vec3<bool> {
  let lhs = tev_compare_input(a, op);
  let rhs = tev_compare_input(b, op);
  return select(lhs > rhs, lhs == rhs, vec3<bool>((op & 1u) != 0u));
}

// each control holds op (4 bits), bias (2), scale (2) and clamp (1).
fn tev_combine(input_a: vec4i, input_b: vec4i, input_c: vec4i, d: vec4i, color: u32, alpha: u32) -> vec4i {
  let a = input_a & vec4i(255);
  let b = input_b & vec4i(255);
  let c = input_c & vec4i(255);
  let control = vec4u(vec3u(color), alpha);
  let op = control & vec4u(15u);
  let bias = (control >> vec4u(4u)) & vec4u(3u);
  let scale = (control >> vec4u(6u)) & vec4u(3u);
  let saturate_output = (control & vec4u(256u)) != vec4u(0u);

  // expand c to 0..256. scale before rounding, except divide-by-two truncates the mix first.
  let weight = c + (c >> vec4u(7u));
  let blend = a * (vec4i(256) - weight) + b * weight;
  let subtract = op == vec4u(1u);
  let halve = scale == vec4u(3u);
  let factor = vec4i(1) << select(scale, vec4u(0u), halve);
  let rounding = select(select(vec4i(128), vec4i(127), subtract), vec4i(0), halve);
  let term = (blend * factor + rounding) >> vec4u(8u);
  let offset = select(vec4i(0), vec4i(128), bias == vec4u(1u)) - select(vec4i(0), vec4i(128), bias == vec4u(2u));
  var result = ((d + offset) * factor + select(term, -term, subtract)) >> select(vec4u(0u), vec4u(1u), halve);

  if (op.r >= 8u) {
    result = vec4i(d.rgb + select(vec3i(0), c.rgb, tev_compare(a.rgb, b.rgb, op.r)), result.a);
  }
  if (op.a >= 8u) {
    // only a8 compares alpha. packed comparisons use this stage's original color inputs.
    let a8 = op.a >= 14u;
    let passed = tev_compare(select(a.rgb, a.aaa, a8), select(b.rgb, b.aaa, a8), op.a).x;
    result.a = d.a + select(0, c.a, passed);
  }
  return clamp(result, select(vec4i(-1024), vec4i(0), saturate_output),
               select(vec4i(1023), vec4i(255), saturate_output));
}

fn tev_output(color: vec3i, alpha: i32) -> vec4f {
  return vec4f(vec4i(color, alpha) & vec4i(255)) / 255.0;
}

fn transform_3x4(v: vec4f, mtx: mat3x4f) -> vec3f {
  return v * mtx;
}

fn project_position(mv_pos: vec3f, proj: mat4x4f) -> vec4f {
  return vec4f(mv_pos, 1.0) * proj;
}

// GX_POINTS: expand single vertex to a square of the game's own pixels
fn expand_point(clip: vec4f, logical_size: vec2f, width: f32, vidx: u32) -> vec4f {
  let x_sign = select(-1.0, 1.0, (vidx & 1u) != 0u);
  let y_sign = select(-1.0, 1.0, vidx >= 2u);
  let offset_ndc = vec2f(x_sign, y_sign) * width / max(logical_size, vec2f(1.0));
  return vec4f(clip.xy + offset_ndc * clip.w, clip.zw);
}

// GX_LINES / GX_LINESTRIP: expand line segment perpendicular to direction, in the game's own pixels
fn expand_line(clip_a: vec4f, clip_b: vec4f, logical_size: vec2f, width: f32, vidx: u32) -> vec4f {
  let size = max(logical_size, vec2f(1.0));
  let ndc_a = clip_a.xy / clip_a.w;
  let ndc_b = clip_b.xy / clip_b.w;
  let delta_px = (ndc_b - ndc_a) / 2.0 * size;
  let dir_px = select(vec2f(1.0, 0.0), normalize(delta_px), dot(delta_px, delta_px) > 1e-10);
  let perp_px = vec2f(-dir_px.y, dir_px.x);
  let offset_ndc = perp_px * width * select(-1.0, 1.0, (vidx & 1u) != 0u) / size;
  let clip_base = select(clip_a, clip_b, vidx >= 2u);
  return vec4f(clip_base.xy + offset_ndc * clip_base.w, clip_base.zw);
}

// sample inside the 1/128 texel interval so normalization cannot round an edge into the previous texel
fn gx_fixed_uv(coord: vec2i, size: vec2f) -> vec2f {
  return (vec2f(coord) + 0.5) / (size * 128.0);
}

// rounding a vertex on the near plane can put z one float above w when z is reversed
fn snap_near_plane(pos: vec4f) -> vec4f {
  var snapped = pos;
  if (pos.w > 0.0 && bitcast<u32>(pos.z) == bitcast<u32>(pos.w) + 1u) {
    snapped.z = pos.w;
  }
  return snapped;
}

// keep the homogeneous depth and a vertex's acceptance by each depth plane
fn depth_clip_data(pos: vec4f) -> vec3f {
  return vec3f(pos.z, select(0.0, 1.0, pos.z >= 0.0), select(0.0, 1.0, pos.z <= pos.w));
}

// leave w intact so the rasterizer still clips at the eye and interpolates in perspective
fn unclipped_position(pos: vec4f) -> vec4f {
  return vec4f(pos.xy, pos.w * 0.5, pos.w);
}

fn reject_outside_depth(planes: vec2f) {
  // a plane rejects the whole primitive only if its flag is identically zero, even at an edge
  if (any(abs(planes) + fwidth(planes) == vec2f(0.0))) {
    discard;
  }
}

// `base` is the 24-bit depth GX_ZT_ADD adds to, or zero
fn z_texture_value(texel: vec4f, format: u32, bias: u32, base: u32) -> u32 {
  let bytes = vec4u(round(clamp(texel, vec4f(0.0), vec4f(1.0)) * 255.0));
  var value = (bytes.r << 16u) | (bytes.g << 8u) | bytes.b;
  if (format == 0u) {
    value = bytes.a;
  } else if (format == 1u) {
    value = (bytes.a << 8u) | bytes.r;
  }
  return (value + bias + base) & 0xFFFFFFu;
}

fn z_texture_depth(value: u32) -> f32 {
  if (value == 0u) {
    return 0.0;
  }
  // value / 0xFFFFFF is always the float after value / 0x1000000. a real division rounds differently per pipeline
  return bitcast<f32>(bitcast<u32>(f32(value) * 0x1p-24) + 1u);
}
)""";

// the reversed depth of a pixel for ShaderConfig::remapsDepth. `plane` is the vec4f that depth_plane made.
inline std::string remapped_depth(std::string_view plane, std::string_view depth) {
  return fmt::format("clamp(dot({}, vec4f(in.pos.xy, 1.0, {})), 0.0, 1.0)", plane, depth);
}

// turns the final `prev` into what the blend unit needs. empty for all normal draws.
constexpr std::string_view logic_source_code(LogicSource source) noexcept {
  switch (source) {
  case LogicSource::Inverse:
    return "\n    prev = 1.0 - clamp(prev, vec4f(0.0), vec4f(1.0));\n";
  case LogicSource::Ones:
    return "\n    prev = vec4f(1.0);\n";
  default:
    return {};
  }
}

// what a fragment shader ends with. `returns` reads `prev`, plus `in.mv_nrm` when that is asked for. `depth` is what
// it writes as depth, or empty.
struct FragmentOutput {
  std::string declaration;
  std::string_view type;
  std::string returns;
};
FragmentOutput build_fragment_output(DstAlphaMode dstAlphaMode, uint32_t normalAttachment, bool writesNormal,
                                     std::string_view depth) noexcept;
} // namespace aurora::gx
