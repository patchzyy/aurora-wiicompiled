#include "clear.hpp"

#include "encoding.hpp"
#include "resources.hpp"
#include "../gx/gx.hpp"
#include "../webgpu/gpu.hpp"
#include "tracy/Tracy.hpp"

namespace aurora::gfx::clear {
using webgpu::g_device;

namespace {
wgpu::ColorWriteMask clear_write_mask(bool clearColor, bool clearAlpha) {
  auto writeMask = wgpu::ColorWriteMask::None;
  if (clearColor) {
    writeMask |= wgpu::ColorWriteMask::Red | wgpu::ColorWriteMask::Green | wgpu::ColorWriteMask::Blue;
  }
  if (clearAlpha) {
    writeMask |= wgpu::ColorWriteMask::Alpha;
  }
  return writeMask;
}

std::string shader_source(const PipelineConfig& config, const RenderTargetLayout& layout) {
  std::string source{config.instances ? R"""(
struct VertexOutput {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) color: vec4f,
};
@vertex
fn vs_main(@builtin(vertex_index) i: u32, @location(0) bounds: vec4f, @location(1) color: vec4f) -> VertexOutput {
    let corner = array<u32, 6>(0, 1, 2, 2, 1, 3)[i];
    let x = select(bounds.x, bounds.z, (corner & 1u) != 0u);
    let y = select(bounds.y, bounds.w, (corner & 2u) != 0u);
    return VertexOutput(vec4f(2.0*x-1.0, 1.0-2.0*y, 0.0, 1.0), color);
}
)""" : R"""(
struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4f,
};

var<private> pos: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2(-1.0, 1.0),
    vec2(-1.0, -3.0),
    vec2(3.0, 1.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vtxIdx: u32, @builtin(instance_index) color: u32) -> VertexOutput {
    var out: VertexOutput;
    out.pos = vec4<f32>(pos[vtxIdx], 0.0, 1.0);
    out.color = unpack4x8unorm(color);
    return out;
}
)"""};

  std::string outputs;
  std::string values;
  if (config.clearColor || config.clearAlpha) {
    outputs += fmt::format("    @location({}) color: vec4f,\n", SceneColorAttachmentIndex);
    values += config.instances || config.blendMode != GX_BM_NONE ? "    out.color = input.color;\n"
                                                                 : "    out.color = vec4f(1.0);\n";
  }
  for (uint32_t i = 0; i < layout.colorAttachmentCount; ++i) {
    if (config.clearDepth && layout.colorAttachments[i].semantic == ColorAttachmentSemantic::Normal) {
      outputs += fmt::format("    @location({0}) normal{0}: vec4f,\n", i);
      values += fmt::format("    out.normal{} = vec4f(0.0);\n", i);
    }
  }
  if (!outputs.empty()) {
    source += fmt::format(R"""(
struct FragmentOutput {{
{0}}};
@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {{
    var out: FragmentOutput;
{1}    return out;
}}
)""",
                          outputs, values);
  } else {
    source += R"""(
@fragment
fn fs_main(input: VertexOutput) {
}
)""";
  }
  return source;
}
} // namespace

wgpu::RenderPipeline create_pipeline(const PipelineConfig& config, const RenderTargetLayout& layout) {
  ZoneScoped;
  const auto source = shader_source(config, layout);
  wgpu::ShaderSourceWGSL sourceDescriptor{};
  sourceDescriptor.code = source.c_str();
  const wgpu::ShaderModuleDescriptor moduleDescriptor{
      .nextInChain = &sourceDescriptor,
      .label = "EFB Clear Module",
  };
  auto module = g_device.CreateShaderModule(&moduleDescriptor);
  constexpr wgpu::PipelineLayoutDescriptor layoutDescriptor{
      .bindGroupLayoutCount = 0,
      .bindGroupLayouts = nullptr,
  };
  auto pipelineLayout = g_device.CreatePipelineLayout(&layoutDescriptor);
  wgpu::BlendState blendState{
      .color =
          wgpu::BlendComponent{
              .operation = wgpu::BlendOperation::Add,
              .srcFactor = wgpu::BlendFactor::Constant,
              .dstFactor = wgpu::BlendFactor::Zero,
          },
      .alpha =
          wgpu::BlendComponent{
              .operation = wgpu::BlendOperation::Add,
              .srcFactor = wgpu::BlendFactor::Constant,
              .dstFactor = wgpu::BlendFactor::Zero,
          },
  };
  if (config.instances || config.blendMode != GX_BM_NONE) {
    blendState = gx::to_blend_state(static_cast<GXBlendMode>(config.blendMode),
                                    static_cast<GXBlendFactor>(config.srcFactor),
                                    static_cast<GXBlendFactor>(config.dstFactor),
                                    static_cast<GXLogicOp>(config.logicOp), UINT32_MAX, false);
  }
  std::array<wgpu::ColorTargetState, MaxColorAttachments> colorTargets{};
  for (uint32_t i = 0; i < layout.colorAttachmentCount; ++i) {
    colorTargets[i] = {
        .format = layout.colorAttachments[i].format,
        .writeMask = config.clearDepth && layout.colorAttachments[i].semantic == ColorAttachmentSemantic::Normal
                         ? wgpu::ColorWriteMask::All
                         : wgpu::ColorWriteMask::None,
    };
  }
  colorTargets[SceneColorAttachmentIndex].blend = &blendState;
  colorTargets[SceneColorAttachmentIndex].writeMask = clear_write_mask(config.clearColor, config.clearAlpha);
  const wgpu::FragmentState fragmentState{
      .module = module,
      .entryPoint = "fs_main",
      .targetCount = layout.colorAttachmentCount,
      .targets = colorTargets.data(),
  };
  const wgpu::DepthStencilState depthStencil{
      .format = layout.depthStencilFormat,
      .depthWriteEnabled = config.clearDepth,
      .depthCompare = gx::to_compare_function(static_cast<GXCompare>(config.depthFunc)),
  };
  const auto label = fmt::format("EFB Clear Pipeline (color {}, alpha {}, depth {})", config.clearColor,
                                 config.clearAlpha, config.clearDepth);
  constexpr wgpu::VertexAttribute attributes[] = {
      {.format = wgpu::VertexFormat::Unorm16x4, .offset = offsetof(PokeInstance, bounds), .shaderLocation = 0},
      {.format = wgpu::VertexFormat::Unorm8x4, .offset = offsetof(PokeInstance, rgba), .shaderLocation = 1},
  };
  const wgpu::VertexBufferLayout instances{
      .stepMode = wgpu::VertexStepMode::Instance,
      .arrayStride = sizeof(PokeInstance),
      .attributeCount = 2,
      .attributes = attributes,
  };
  const wgpu::RenderPipelineDescriptor pipelineDescriptor{
      .label = label.c_str(),
      .layout = pipelineLayout,
      .vertex = wgpu::VertexState{.module = module, .entryPoint = "vs_main",
                                  .bufferCount = config.instances ? 1u : 0u,
                                  .buffers = config.instances ? &instances : nullptr},
      .primitive = wgpu::PrimitiveState{.topology = wgpu::PrimitiveTopology::TriangleList},
      .depthStencil = layout.depthStencilFormat != wgpu::TextureFormat::Undefined ? &depthStencil : nullptr,
      .multisample = wgpu::MultisampleState{.count = layout.sampleCount},
      .fragment = &fragmentState,
  };
  return g_device.CreateRenderPipeline(&pipelineDescriptor);
}

void render(const DrawData& data, const wgpu::RenderPassEncoder& pass, const wgpu::Extent3D& targetSize) {
  if (!bind_pipeline(data.pipeline, pass)) {
    return;
  }

  if (data.instances.size != 0) {
    pass.SetViewport(0.f, 0.f, targetSize.width, targetSize.height, 0.f, 1.f);
    pass.SetScissorRect(0, 0, targetSize.width, targetSize.height);
    pass.SetVertexBuffer(0, detail::resources().vertexBuffer, data.instances.offset, data.instances.size);
    pass.Draw(6, data.instances.size / sizeof(PokeInstance));
    return;
  }
  pass.SetBlendConstant(&data.color);
  pass.SetViewport(0.f, 0.f, static_cast<float>(targetSize.width), static_cast<float>(targetSize.height), data.depth,
                   data.depth);
  pass.SetScissorRect(data.rect.x, data.rect.y, data.rect.width, data.rect.height);
  pass.Draw(3, 1, 0, data.singleColor);
}
} // namespace aurora::gfx::clear
