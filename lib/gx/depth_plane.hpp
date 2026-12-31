#pragma once

#include "gx.hpp"

#include <array>
#include <cmath>
#include <optional>

namespace aurora::gx {
static_assert(UseReversedZ, "depth planes are in reversed depth");

// Whether a WebGPU viewport can hold the depth range. The two steps are for ranges that rounding puts just outside.
inline bool fits_viewport(const gfx::Viewport& viewport) noexcept {
  constexpr float Rounding = 2.f / 16777215.f;
  return viewport.znear >= -Rounding && viewport.znear <= viewport.zfar && viewport.zfar <= 1.f + Rounding;
}

// The viewport to rasterize with. A range that doesn't fit is left to the shader.
inline gfx::Viewport rasterized_viewport(gfx::Viewport viewport) noexcept {
  if (!fits_viewport(viewport)) {
    viewport.znear = 0.f;
    viewport.zfar = 1.f;
  }
  return viewport;
}

// Whether draws lie on the last triangle before GXSetCoPlanar.
inline bool frozen_depth(const GXState& state) noexcept { return state.coplanar.enabled && state.coplanar.known; }

// Whether draws get their depth from the fragment shader: it is frozen, or its range is not one of WebGPU's.
inline bool remaps_depth(const GXState& state) noexcept {
  return frozen_depth(state) || !fits_viewport(state.renderViewport);
}

// What the shader multiplies the pixel's x, y, 1 and rasterized depth with.
inline Vec4<float> depth_plane(const GXState& state) noexcept {
  if (!frozen_depth(state)) {
    const auto& viewport = state.renderViewport;
    return {0.f, 0.f, 1.f - viewport.zfar, viewport.zfar - viewport.znear};
  }
  // equal on hardware, but the rasterizer rounds in other places. half a pixel also covers multisampling.
  auto plane = state.coplanar.plane;
  const float slack = (std::abs(plane[0]) + std::abs(plane[1])) * 0.5f + 0x1p-22f;
  switch (state.depthFunc) {
  case GX_EQUAL:
  case GX_LEQUAL:
  case GX_GREATER:
    plane[2] += slack;
    break;
  case GX_LESS:
  case GX_GEQUAL:
    plane[2] -= slack;
    break;
  default:
    break;
  }
  return plane;
}

// The reversed depth of a triangle as a plane over the render target. None if the triangle has no area.
inline std::optional<Vec4<float>> triangle_depth_plane(const std::array<Vec4<float>, 3>& clip,
                                                       const gfx::Viewport& viewport) noexcept {
  using Vec = std::array<double, 3>;
  const auto cross = [](const Vec& a, const Vec& b) {
    return Vec{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  };
  const auto dot = [](const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  const auto corner = [&](size_t i) { return Vec{clip[i][0], clip[i][1], clip[i][3]}; };
  const std::array corners{corner(0), corner(1), corner(2)};
  const std::array normals{cross(corners[1], corners[2]), cross(corners[2], corners[0]),
                           cross(corners[0], corners[1])};
  const double area = dot(corners[0], normals[0]);
  // what rounding makes of three floats in a line is up to about 1e-7 wide
  for (size_t i = 0; i < corners.size(); ++i) {
    if (area * area <= 1e-12 * dot(corners[i], corners[i]) * dot(normals[i], normals[i])) {
      return std::nullopt;
    }
  }
  // z / w = a * x / w + b * y / w + c, which also holds for corners behind the camera
  Vec plane;
  for (size_t i = 0; i < plane.size(); ++i) {
    plane[i] = (clip[0][2] * normals[0][i] + clip[1][2] * normals[1][i] + clip[2][2] * normals[2][i]) / area;
  }
  if (viewport.width == 0.f || viewport.height == 0.f) {
    return std::nullopt;
  }
  const double scale = double{viewport.znear} - viewport.zfar;
  const double x = 2 * plane[0] / viewport.width;
  const double y = -2 * plane[1] / viewport.height;
  const double origin = plane[2] - plane[0] - x * viewport.left + plane[1] - y * viewport.top;
  return Vec4<float>{static_cast<float>(scale * x), static_cast<float>(scale * y),
                     static_cast<float>(1.0 - viewport.zfar + scale * origin), 0.f};
}
} // namespace aurora::gx
