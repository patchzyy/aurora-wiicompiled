#pragma once

#include "types.hpp"

#include <dolphin/gx/GXEnum.h>

#include <array>

namespace aurora::gfx::tex_copy_conv {

enum class SampleFilter : uint8_t {
  Nearest,
  Linear,
};

struct alignas(16) Uniforms {
  Vec2<float> offset;
  Vec2<float> scale{1.f, 1.f};
  // GX vertical copy filter taps (prev, current, next) and whether the filter is active.
  Vec4<float> copyFilter{0.f, 64.f, 0.f, 0.f};
  // Opaque alpha, filter row stride in texels, clamp UV top and bottom.
  Vec4<float> flags{0.f, 1.f, 0.f, 1.f};
  float gammaExponent = 1.f;
  uint32_t convertToYuv = 0;
  uint32_t quantizeRgba6 = 0;
  uint32_t filterMask = 0x1ffu;
};
static_assert(sizeof(Uniforms) == 64);

struct ConvRequest {
  GXTexFmt fmt;
  GXPixelFmt srcFmt;
  wgpu::TextureView srcView; // View of resolved EFB / offscreen color/depth
  Range uniformRange;        // Uniforms
  TextureHandle dst;         // Destination texture
  SampleFilter sampleFilter = SampleFilter::Nearest;
  ClipRect dstRect{};
};

bool needs_conversion(GXTexFmt fmt);

void initialize();
void shutdown();
void run(const wgpu::CommandEncoder& cmd, const ConvRequest& req);
void blit(const wgpu::CommandEncoder& cmd, const ConvRequest& req);

bool snapshot_depth_supported() noexcept;
void snapshot_depth(const wgpu::CommandEncoder& cmd, const wgpu::TextureView& srcDepth, uint32_t msaaSamples,
                    const wgpu::TextureView& dst);

// Copies the color and depth of a single-sampled efb, except for what is inside `skipped`. Needs core features, a depth
// texture can't be copied in parts without a draw.
void copy_outside(const wgpu::CommandEncoder& cmd, const wgpu::Texture& srcColor, const wgpu::Texture& srcDepth,
                  const wgpu::Texture& dstColor, const wgpu::Texture& dstDepth, const ClipRect& skipped);

} // namespace aurora::gfx::tex_copy_conv
