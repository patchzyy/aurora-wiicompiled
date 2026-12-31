#pragma once

#include "../gfx/pipeline_cache.hpp"
#include "gx.hpp"

#include <span>

namespace aurora::gx {
struct DrawData {
  gfx::PipelineRef pipeline;
  // draws in for `pipeline` until that one is compiled; 0 when the draw recorded no ubershader config.
  gfx::PipelineRef uberPipeline = 0;
  // Resolved at record time so encoding skips the bind group cache lookup; null keeps the bound group.
  WGPUBindGroup textureBindGroup;
  gfx::Range vertRange;
  gfx::Range idxRange;
  uint32_t uniformOffset;
  // consecutive triangles proven disjoint at the recorded pose
  uint32_t logicBatchSize = 1;
  // Its number among the draws recorded for frame interpolation (see g_blendedBlocks), or UINT32_MAX.
  uint32_t blendedDraw = UINT32_MAX;
  InterpolatedVertices interpVertices;
  DrawImmediateData immediateData;
  uint16_t vtxCount;
  uint16_t instanceCount;
  uint32_t indexCount;
  uint32_t dstAlpha;
};

namespace fifo {
u32 logic_batch_size(GXVtxFmt fmt, std::span<const u8> vertices, u16 count, std::span<const u8> indices) noexcept;
}

constexpr uint32_t GXPipelineConfigVersion = 15;
struct PipelineConfig {
  uint32_t version = GXPipelineConfigVersion;
  uint32_t msaaSamples = 1; // deprecated
  ShaderConfig shaderConfig;
  GXCompare depthFunc;
  GXCullMode cullMode;
  GXBlendMode blendMode;
  GXBlendFactor blendFacSrc, blendFacDst;
  GXLogicOp blendOp;
  uint32_t dstAlpha;
  uint32_t polygonOffsetBits;
  uint32_t polygonOffsetScaleBits;
  uint32_t polygonOffsetClampBits;
  bool depthCompare, depthUpdate, alphaUpdate, colorUpdate;
};
static_assert(std::has_unique_object_representations_v<PipelineConfig>);

enum UberPipelineFlag : u32 {
  UberColor = 1 << 0,
  UberAlpha = 1 << 1,
  UberDepth = 1 << 2,
  UberZTexture = 1 << 3, // the shader writes the depth, also without a z texture
  UberInverse = 1 << 4,  // LogicSource
  UberOnes = 1 << 5,
  UberInvertsDestination = 1 << 6,
};

// the state of a draw that a shader can't switch. draws that agree on it share one ubershader pipeline.
struct UberPipelineConfig {
  GXCompare depthFunc = GX_ALWAYS;
  GXCullMode cullMode = GX_CULL_NONE;
  GXBlendMode blendMode = GX_BM_NONE; // GX_BM_LOGIC only stands for the kinds of GX_LO_OR
  GXBlendFactor blendFacSrc = GX_BL_ONE;
  GXBlendFactor blendFacDst = GX_BL_ZERO;
  u32 flags = 0;
  u32 dstAlpha = UINT32_MAX; // 255 for every nonzero value, the draw sets the real one as blend constant
  u32 polygonOffsetBits = 0;
  u32 polygonOffsetScaleBits = 0;
  u32 polygonOffsetClampBits = 0;

  bool operator==(const UberPipelineConfig&) const = default;
};
static_assert(std::has_unique_object_representations_v<UberPipelineConfig>);
UberPipelineConfig uber_pipeline_config(const PipelineConfig& config) noexcept;

struct PipelineOptions {
  DstAlphaMode dstAlphaMode = DstAlphaMode::None;
  bool colorUpdate = false;
  bool alphaUpdate = false;
  bool depthUpdate = false;
  bool optional = false; // a driver may refuse it, that gives no pipeline instead of a fatal error
};

gfx::CompiledPipeline create_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout);
gfx::CompiledPipeline create_pipeline(const UberPipelineConfig& config, const gfx::RenderTargetLayout& layout);
void render(const DrawData& data, const wgpu::RenderPassEncoder& pass);
// Forgets the pass state render() skips re-setting. Call at pass boundaries and after any other code
// changed the pass state.
void reset_encode_state() noexcept;
// native-frame draws encoded with the ubershader since the last call. render worker only.
uint32_t take_uber_draw_count() noexcept;

void queue_surface(const u8* dlStart, uint32_t dlSize, bool bigEndian) noexcept;
} // namespace aurora::gx
