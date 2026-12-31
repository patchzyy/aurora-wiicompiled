#pragma once

#include <aurora/gfx.hpp>

#include "types.hpp"

#include <array>

#include <webgpu/webgpu_cpp.h>

namespace aurora::gfx::clear {
struct PokeInstance {
  uint16_t bounds[4];
  uint8_t rgba[4];
};

struct DrawData {
  PipelineRef pipeline;
  wgpu::Color color;
  float depth = 0.f;
  ClipRect rect{};
  Range instances{};
  uint32_t singleColor = 0;
};

constexpr uint32_t ClearPipelineConfigVersion = 6;
struct PipelineConfig {
  uint32_t version = ClearPipelineConfigVersion;
  bool clearColor = true;
  bool clearAlpha = true;
  bool clearDepth = true;
  bool instances = false;
  uint8_t depthFunc = GX_ALWAYS;
  uint8_t blendMode = GX_BM_NONE;
  uint8_t srcFactor = GX_BL_ONE;
  uint8_t dstFactor = GX_BL_ZERO;
  uint8_t logicOp = GX_LO_COPY;
  uint8_t _pad[3]{};
};
static_assert(std::has_unique_object_representations_v<PipelineConfig>);

wgpu::RenderPipeline create_pipeline(const PipelineConfig& config, const RenderTargetLayout& layout);
void render(const DrawData& data, const wgpu::RenderPassEncoder& pass, const wgpu::Extent3D& targetSize);
} // namespace aurora::gfx::clear
