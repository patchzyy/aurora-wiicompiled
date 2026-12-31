#include "pipeline.hpp"
#include "frame_interpolation.hpp"

#include "../gfx/encoding.hpp"
#include "../gfx/recording.hpp"
#include "../gfx/resources.hpp"
#include "../gfx/pipeline_cache.hpp"
#include "../gfx/resource_cache.hpp"

#include "gx_fmt.hpp"
#include "shader_info.hpp"
#include "uber_shader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string_view>
#include <utility>

#include <tracy/Tracy.hpp>

namespace aurora::gx {

namespace {
// the exact shader and the ubershader both come through here, so their fixed state can't drift apart.
template <typename ShaderFor>
gfx::CompiledPipeline create_passes(const PipelineConfig& config, const gfx::RenderTargetLayout& layout,
                                    std::string_view name, bool optional, ShaderFor&& shaderFor) {
  const auto create = [&](const PipelineOptions& options, const char* passName) {
    const auto label = fmt::format("{} {}", name, passName);
    return build_pipeline(config, layout, options, {}, shaderFor(options.dstAlphaMode), label.c_str());
  };

  PipelineOptions options{
      .colorUpdate = config.colorUpdate,
      .alphaUpdate = config.alphaUpdate,
      .depthUpdate = config.depthUpdate,
      .optional = optional,
  };
  gfx::CompiledPipeline pipeline;
  if (config.alphaUpdate && config.dstAlpha != UINT32_MAX && config.dstAlpha != 0) {
    const auto usesSourceAlpha = [](GXBlendFactor factor) {
      return factor == GX_BL_SRCALPHA || factor == GX_BL_INVSRCALPHA;
    };
    const bool needsSourceAlpha = config.colorUpdate && config.blendMode == GX_BM_BLEND &&
                                  (usesSourceAlpha(config.blendFacSrc) || usesSourceAlpha(config.blendFacDst));
    if (!needsSourceAlpha) {
      options.dstAlphaMode = DstAlphaMode::Replace;
    } else if (webgpu::g_dualSourceBlendingSupported && layout.colorAttachmentCount == 1) {
      options.dstAlphaMode = DstAlphaMode::DualSource;
    } else {
      // Write alpha before RGB, no depth write
      auto alpha = options;
      alpha.dstAlphaMode = DstAlphaMode::Replace;
      alpha.colorUpdate = false;
      alpha.depthUpdate = false;
      pipeline.prepass = create(alpha, "alpha");
      if (!pipeline.prepass) {
        return {};
      }
      options.alphaUpdate = false;
    }
  }
  pipeline.main = create(options, "main");
  if (!pipeline.main) {
    return {};
  }
  return pipeline;
}

// a fixed destination alpha doesn't blend, so without color writes nothing does
bool blends(const PipelineConfig& config) noexcept {
  return config.colorUpdate || (config.alphaUpdate && config.dstAlpha == UINT32_MAX);
}

// the state that inverts what is there, for the draw before `config`'s own. it needs LogicSource::Ones.
PipelineConfig inverting_state(PipelineConfig config) noexcept {
  config.blendMode = GX_BM_BLEND;
  config.blendFacSrc = GX_BL_INVDSTCLR;
  config.blendFacDst = GX_BL_ZERO;
  config.depthUpdate = false;
  config.shaderConfig.logicSource = underlying(LogicSource::Ones);
  return config;
}
} // namespace

gfx::CompiledPipeline create_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout) {
  ZoneScoped;
  const auto hash = xxh3_hash(layout.key, xxh3_hash(config, static_cast<HashType>(gfx::ShaderType::GX)));
  const auto name = fmt::format("GX Pipeline {:x}", hash);
  const auto create = [&](const PipelineConfig& state) {
    return create_passes(state, layout, name, false, [&](DstAlphaMode dstAlphaMode) {
      return build_shader(state.shaderConfig, layout, dstAlphaMode);
    });
  };
  auto pipeline = create(config);
  if (inverts_destination(config.blendMode, config.blendOp) && blends(config)) {
    pipeline.prepass = create(inverting_state(config)).main;
    pipeline.invertsDestination = true;
  }
  return pipeline;
}

gfx::CompiledPipeline create_pipeline(const UberPipelineConfig& config, const gfx::RenderTargetLayout& layout) {
  ZoneScoped;
  const PipelineConfig fixedState{
      .depthFunc = config.depthFunc,
      .cullMode = config.cullMode,
      .blendMode = config.blendMode,
      .blendFacSrc = config.blendFacSrc,
      .blendFacDst = config.blendFacDst,
      .blendOp = GX_LO_OR,
      .dstAlpha = config.dstAlpha,
      .polygonOffsetBits = config.polygonOffsetBits,
      .polygonOffsetScaleBits = config.polygonOffsetScaleBits,
      .polygonOffsetClampBits = config.polygonOffsetClampBits,
      .depthCompare = true,
      .depthUpdate = (config.flags & UberDepth) != 0,
      .alphaUpdate = (config.flags & UberAlpha) != 0,
      .colorUpdate = (config.flags & UberColor) != 0,
  };
  const auto hash = xxh3_hash(layout.key, xxh3_hash(config, static_cast<HashType>(gfx::ShaderType::GXUber)));
  const auto name = fmt::format("GX Uber Pipeline {:x}", hash);
  const auto create = [&](const PipelineConfig& state, LogicSource logicSource) {
    return create_passes(state, layout, name, true, [&](DstAlphaMode dstAlphaMode) {
      return build_uber_shader({
          .dualSource = dstAlphaMode == DstAlphaMode::DualSource,
          .dstAlphaReplace = dstAlphaMode == DstAlphaMode::Replace,
          .writesDepth = (config.flags & UberZTexture) != 0,
          .logicSource = logicSource,
          .normalAttachment = normal_attachment(layout),
      });
    });
  };
  auto pipeline = create(fixedState, (config.flags & UberInverse) != 0 ? LogicSource::Inverse
                                     : (config.flags & UberOnes) != 0  ? LogicSource::Ones
                                                                       : LogicSource::Color);
  if (pipeline.main && (config.flags & UberInvertsDestination) != 0) {
    pipeline.prepass = create(inverting_state(fixedState), LogicSource::Ones).main;
    pipeline.invertsDestination = true;
    if (!pipeline.prepass) {
      return {};
    }
  }
  return pipeline;
}

UberPipelineConfig uber_pipeline_config(const PipelineConfig& config) noexcept {
  UberPipelineConfig out{
      .cullMode = config.cullMode,
      .flags = (config.colorUpdate ? UberColor : 0u) | (config.alphaUpdate ? UberAlpha : 0u) |
               (config.shaderConfig.writes_depth() ? UberZTexture : 0u),
      .polygonOffsetBits = config.polygonOffsetBits,
      .polygonOffsetScaleBits = config.polygonOffsetScaleBits,
      .polygonOffsetClampBits = config.polygonOffsetClampBits,
  };
  if (config.depthCompare) {
    out.depthFunc = config.depthFunc;
    out.flags |= config.depthUpdate ? UberDepth : 0u;
  }
  if (config.alphaUpdate && config.dstAlpha != UINT32_MAX) {
    out.dstAlpha = config.dstAlpha != 0 ? 255 : 0;
  }
  if (blends(config)) {
    const auto blend = resolve_blend(config.blendMode, config.blendFacSrc, config.blendFacDst, config.blendOp);
    out.blendMode = blend.mode;
    out.blendFacSrc = blend.src;
    out.blendFacDst = blend.dst;
    switch (logic_source(config.blendMode, config.blendOp)) {
    case LogicSource::Inverse:
      out.flags |= UberInverse;
      break;
    case LogicSource::Ones:
      out.flags |= UberOnes;
      break;
    default:
      break;
    }
    if (inverts_destination(config.blendMode, config.blendOp)) {
      out.flags |= UberInvertsDestination;
    }
  }
  return out;
}

namespace {
// Pass state set by the previous GX draw, so consecutive draws skip redundant encoder calls and the
// pipeline cache lookup. Only touched by the thread encoding render passes.
struct EncodeState {
  gfx::PipelineRef pipelineRef = 0;
  gfx::CompiledPipeline pipeline;
  bool hasImmediates = false;
  DrawImmediateData immediates;
  uint32_t uniformOffset = UINT32_MAX;
  WGPUBindGroup textureBindGroup = nullptr;
  bool indexBufferBound = false;
  uint32_t dstAlpha = UINT32_MAX;
};
EncodeState sEncodeState;
uint32_t sUberDrawCount = 0;

// each fragment must invert the result of the preceding primitive, including in a merged display list.
void draw_inverting(const DrawData& data, const gfx::CompiledPipeline& pipeline, const wgpu::RenderPassEncoder& pass,
                    bool moved) {
  const auto pair = [&](auto draw) {
    gfx::bind_pipeline(pipeline.prepass, pass);
    draw();
    gfx::bind_pipeline(pipeline.main, pass);
    draw();
  };
  const uint32_t firstIndex = data.idxRange.offset / sizeof(uint16_t);
  if (data.instanceCount > 1) {
    // a line or point expands to one quad per instance
    for (uint32_t i = 0; i < data.instanceCount; ++i) {
      pair([&] { pass.DrawIndexed(data.indexCount, 1, firstIndex, 0, i); });
    }
    return;
  }
  const uint32_t count = data.indexCount ? data.indexCount : data.vtxCount;
  const uint32_t batch = moved ? 3 : 3 * data.logicBatchSize;
  for (uint32_t i = 0; i < count; i += batch) {
    const uint32_t size = std::min(count - i, batch);
    if (data.indexCount != 0) {
      pair([&] { pass.DrawIndexed(size, 1, firstIndex + i); });
    } else {
      pair([&] { pass.Draw(size, 1, i); });
    }
  }
}
} // namespace

void reset_encode_state() noexcept { sEncodeState = {}; }

uint32_t take_uber_draw_count() noexcept { return std::exchange(sUberDrawCount, 0); }

void render(const DrawData& data, const wgpu::RenderPassEncoder& pass) {
  auto& state = sEncodeState;
  if (!state.pipeline.main || state.pipelineRef != data.pipeline) {
    // holds the ubershader's ref while that stands in, so the next draw asks for its own pipeline again.
    state.pipeline = {};
    state.pipelineRef = gfx::get_pipeline(data.pipeline, data.uberPipeline, state.pipeline);
    if (state.pipelineRef == 0) {
      return;
    }
  }
  // replayed slots draw the frame again and don't count.
  if (state.pipelineRef == data.uberPipeline && g_blendedBlocks.empty()) {
    ++sUberDrawCount;
  }
  const auto& pipeline = state.pipeline;
  const auto& resources = gfx::detail::resources();
  static_assert(offsetof(DrawImmediateData, vtxStart) == 0 && sizeof(DrawImmediateData::vtxStart) == 4);
  constexpr size_t vtxStartBytes = sizeof(DrawImmediateData::vtxStart);
  DrawImmediateData immediateData = data.immediateData;
  const uint32_t blendedBlock =
      data.blendedDraw < g_blendedBlocks.size() ? g_blendedBlocks[data.blendedDraw] : NoBlendedCopy;
  const uint32_t blendedVertices =
      data.blendedDraw < g_blendedVertices.size() ? g_blendedVertices[data.blendedDraw] : NoBlendedCopy;
  if (blendedVertices != NoBlendedCopy) {
    immediateData.vtxStart = blendedVertices;
  }
  const auto& skin = data.interpVertices;
  const auto skinOffset = skin.mesh < g_skinOffsets.size() ? g_skinOffsets[skin.mesh] : skin.native;
  if (skinOffset != NoBlendedCopy) {
    immediateData.arrayStart[0] = skinOffset;
    immediateData.arrayStart[1] = immediateData.arrayStart[0] + skin.normalOffset;
  }
  if (!state.hasImmediates) {
    pass.SetImmediates(0, &immediateData, sizeof(immediateData));
    state.immediates = immediateData;
    state.hasImmediates = true;
  } else if (std::memcmp(&state.immediates, &immediateData, sizeof(immediateData)) != 0) {
    // Immediates persist through the pass, so a draw that only moves its vertex range rewrites just that word.
    const auto* previous = reinterpret_cast<const uint8_t*>(&state.immediates);
    const auto* next = reinterpret_cast<const uint8_t*>(&immediateData);
    if (std::memcmp(previous + vtxStartBytes, next + vtxStartBytes, sizeof(immediateData) - vtxStartBytes) == 0) {
      pass.SetImmediates(0, &immediateData.vtxStart, vtxStartBytes);
    } else {
      pass.SetImmediates(0, &immediateData, sizeof(immediateData));
    }
    state.immediates = immediateData;
  }
  const uint32_t uniformOffset = blendedBlock != NoBlendedCopy ? blendedBlock : data.uniformOffset;
  if (uniformOffset != state.uniformOffset) {
    pass.SetBindGroup(1, resources.uniformBindGroup, 1, &uniformOffset);
    state.uniformOffset = uniformOffset;
  }
  const WGPUBindGroup blendedTextures =
      data.blendedDraw < g_blendedTextures.size() ? g_blendedTextures[data.blendedDraw] : nullptr;
  const WGPUBindGroup textures = blendedTextures != nullptr ? blendedTextures : data.textureBindGroup;
  if (textures != nullptr && textures != state.textureBindGroup) {
    wgpuRenderPassEncoderSetBindGroup(pass.Get(), 2, textures, 0, nullptr);
    state.textureBindGroup = textures;
  }
  if (data.indexCount != 0 && !state.indexBufferBound) {
    // Bound whole once per pass; each draw selects its range with firstIndex.
    pass.SetIndexBuffer(resources.indexBuffer, wgpu::IndexFormat::Uint16);
    state.indexBufferBound = true;
  }
  if (data.dstAlpha != UINT32_MAX && data.dstAlpha != state.dstAlpha) {
    const wgpu::Color color{0.f, 0.f, 0.f, data.dstAlpha / 255.f};
    pass.SetBlendConstant(&color);
    state.dstAlpha = data.dstAlpha;
  }
  const auto draw = [&] {
    if (data.indexCount == 0) {
      pass.Draw(data.vtxCount, data.instanceCount);
    } else {
      pass.DrawIndexed(data.indexCount, data.instanceCount, data.idxRange.offset / 2); // Uint16 indices
    }
  };
  if (pipeline.prepass) {
    if (pipeline.invertsDestination) {
      const bool moved =
          blendedBlock != NoBlendedCopy || blendedVertices != NoBlendedCopy || skinOffset != NoBlendedCopy;
      draw_inverting(data, pipeline, pass, moved);
      return;
    }
    gfx::bind_pipeline(pipeline.prepass, pass);
    draw();
  }
  gfx::bind_pipeline(pipeline.main, pass);
  draw();
}

} // namespace aurora::gx
