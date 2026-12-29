#include "temporal.hpp"

#include "encoding.hpp"
#include "frame.hpp"
#include "frame_packet.hpp"
#include "pipeline_cache.hpp"
#include "presentation.hpp"
#include "tex_copy_conv.hpp"
#include "texture.hpp"
#include "../dolphin/vi/vi_internal.hpp"
#include "../gx/gx.hpp"
#include "../webgpu/gpu.hpp"
#include "../window.hpp"

#include <aurora/gfx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace aurora::gfx::temporal {
namespace dlss = webgpu::dlss;
using webgpu::g_device;
using webgpu::g_queue;

namespace detail {
State g_state;
float g_sceneDepthStart = 2.f;
float g_unitsPerMeter = 100.f;
} // namespace detail

namespace {
constexpr Module Log{"aurora::gfx::temporal"};

// Settings, written by any thread.
std::atomic<AuroraDlssMode> s_requestedMode{AURORA_DLSS_OFF};
std::atomic_uint32_t s_requestedGeneratedFrames{0};
// An evaluation failed; the feature stays off until something changes. Set by the render worker.
std::atomic_bool s_upscaleFailed{false};
std::atomic_bool s_generationFailed{false};
// The last frame used the features (the render worker's view, for the status).
std::atomic_bool s_upscaledLastFrame{false};
std::atomic_bool s_generatedLastFrame{false};

// What apply_settings last acted on.
struct Applied {
  PlanInput input;
  uint32_t framebufferGeneration = 0;
  bool valid = false;
};
Applied s_applied;
// A window being resized has another size in every frame, and DLSS is set up for one: it waits until the size stays.
constexpr uint32_t SteadyFrames = 15;
PlanInput s_lastInput;
uint32_t s_steadyFrames = 0;
// Pipelines for passes with a motion target are being compiled, or have been.
bool s_preparing = false;
bool s_prepared = false;
// Which features they are for, and what stands in the way of each.
std::array<bool, 2> s_preparingFor{};
dlss::Outcome s_preparingOutcome;
std::chrono::steady_clock::time_point s_preparingSince;

std::mutex s_infoMutex;
AuroraDlssInfo s_info{};

struct PassParams {
  float scaleX = 1.f;
  float scaleY = 1.f;
  float pictureScaleX = 1.f;
  float pictureScaleY = 1.f;
  float depthScale = 1.f;
  std::array<float, 3> pad{};
};
static_assert(sizeof(PassParams) == 32);

struct Resources {
  wgpu::Sampler sampler;
  wgpu::BindGroupLayout guidesLayout;
  wgpu::BindGroupLayout pictureLayout;
  wgpu::BindGroupLayout joinLayout;
  wgpu::BindGroupLayout composeLayout;
  wgpu::RenderPipeline guidesPipeline;
  wgpu::RenderPipeline picturePipeline;
  wgpu::RenderPipeline coveragePipeline;
  wgpu::RenderPipeline joinPipeline;
  wgpu::RenderPipeline composePipeline;
  // The joined scene before the 2D layers go over it.
  webgpu::TextureWithSampler withoutOverlay;
  // At the size of the picture in the window: how much the 2D layers cover, and a generated picture under them.
  webgpu::TextureWithSampler overlayCoverage;
  webgpu::TextureWithSampler composed;
  // The finished picture in that size, if it has another one.
  webgpu::TextureWithSampler scaledPicture;
  // Valid until the framebuffers or DLSS's textures change.
  wgpu::BindGroup guides;
  wgpu::BindGroup sceneColor;
  wgpu::BindGroup joinUpscaled;
  wgpu::BindGroup joinPlain;
  wgpu::BindGroup coverage;
  // Valid for one frame.
  wgpu::BindGroup compose;
};
Resources s_resources;

// Render worker only.
uint32_t s_jitterIndex = 0;
Vec2<float> s_jitter;
bool s_sceneHistory = false;
bool s_generationHistory = false;
// The moment the last picture of the scene shows: 0 is the frame before the one being encoded, 1 is that itself. Less
// than 0 if the frame before was last shown before its end.
float s_previousWeight = 0.f;
// Whether the scene of the frame being encoded has not been drawn in any picture yet.
bool s_firstPicture = true;
// Where gx keeps the jitter of the frame itself.
uint32_t s_jitterSlot = 0;
// What the pictures being generated are made of.
std::vector<dlss::View> s_followedViews;
GenerationBudget s_generationBudget;
uint32_t s_generationCount = 0;

constexpr std::string_view ShaderSource = R"(
struct Params {
    // From a target pixel to the pixel of the scene it shows.
    scale: vec2f,
    // From a target pixel to a position in the picture, 0 to 1.
    picture_scale: vec2f,
    depth_scale: f32,
};
var<immediate> params: Params;

@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

@group(0) @binding(0) var guide_depth: texture_depth_2d;
@group(0) @binding(1) var guide_motion: texture_2d<f32>;
struct Guides {
    @location(0) depth: f32,
    @location(1) motion: vec2f,
};
@fragment fn fs_guides(@builtin(position) pos: vec4f) -> Guides {
    let texel = vec2i(pos.xy * params.scale);
    var out: Guides;
    out.depth = min(textureLoad(guide_depth, texel, 0) * params.depth_scale, 1.0);
    out.motion = textureLoad(guide_motion, texel, 0).xy / params.scale;
    return out;
}

@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var picture_sampler: sampler;
@fragment fn fs_picture(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return vec4f(textureSampleLevel(picture, picture_sampler, pos.xy * params.picture_scale, 0.0).rgb, 1.0);
}

@fragment fn fs_coverage(@builtin(position) pos: vec4f) -> @location(0) f32 {
    return clamp(textureSampleLevel(picture, picture_sampler, pos.xy * params.picture_scale, 0.0).r, 0.0, 1.0);
}

@group(0) @binding(2) var scene_color: texture_2d<f32>;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
struct Joined {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
};
@fragment fn fs_join(@builtin(position) pos: vec4f) -> Joined {
    let texel = vec2i(pos.xy * params.scale);
    var out: Joined;
    out.color = vec4f(textureSampleLevel(picture, picture_sampler, pos.xy * params.picture_scale, 0.0).rgb,
                      textureLoad(scene_color, texel, 0).a);
    out.depth = textureLoad(scene_depth, texel, 0);
    return out;
}

@group(0) @binding(1) var picture_without_overlay: texture_2d<f32>;
@group(0) @binding(2) var generated: texture_2d<f32>;
@group(0) @binding(3) var overlay_coverage: texture_2d<f32>;
// Generating changed the scene, which shows as far as nothing covers it. The 2D layers stay as they are in `picture`.
@fragment fn fs_compose(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let texel = vec2i(pos.xy);
    let change = textureLoad(generated, texel, 0).rgb - textureLoad(picture_without_overlay, texel, 0).rgb;
    let shown = 1.0 - textureLoad(overlay_coverage, texel, 0).r;
    return vec4f(textureLoad(picture, texel, 0).rgb + change * shown, 1.0);
}
)";

wgpu::BindGroupLayoutEntry texture_entry(uint32_t binding, wgpu::TextureSampleType type) {
  return {
      .binding = binding,
      .visibility = wgpu::ShaderStage::Fragment,
      .texture = {.sampleType = type, .viewDimension = wgpu::TextureViewDimension::e2D},
  };
}

wgpu::BindGroupLayoutEntry sampler_entry(uint32_t binding) {
  return {
      .binding = binding,
      .visibility = wgpu::ShaderStage::Fragment,
      .sampler = {.type = wgpu::SamplerBindingType::Filtering},
  };
}

wgpu::BindGroupLayout make_layout(std::span<const wgpu::BindGroupLayoutEntry> entries) {
  const wgpu::BindGroupLayoutDescriptor descriptor{
      .label = "DLSS pass layout",
      .entryCount = entries.size(),
      .entries = entries.data(),
  };
  return g_device.CreateBindGroupLayout(&descriptor);
}

wgpu::BindGroup make_bind_group(const wgpu::BindGroupLayout& layout, std::span<const wgpu::BindGroupEntry> entries) {
  const wgpu::BindGroupDescriptor descriptor{
      .label = "DLSS pass",
      .layout = layout,
      .entryCount = entries.size(),
      .entries = entries.data(),
  };
  return g_device.CreateBindGroup(&descriptor);
}

wgpu::BindGroup make_picture_bind_group(const wgpu::TextureView& picture) {
  const std::array entries{
      wgpu::BindGroupEntry{.binding = 0, .textureView = picture},
      wgpu::BindGroupEntry{.binding = 1, .sampler = s_resources.sampler},
  };
  return make_bind_group(s_resources.pictureLayout, entries);
}

wgpu::RenderPipeline make_pipeline(const wgpu::ShaderModule& module, const wgpu::BindGroupLayout& layout,
                                   const char* entryPoint, std::span<const wgpu::TextureFormat> formats,
                                   wgpu::TextureFormat depthFormat = wgpu::TextureFormat::Undefined) {
  const wgpu::PipelineLayoutDescriptor layoutDescriptor{
      .bindGroupLayoutCount = 1,
      .bindGroupLayouts = &layout,
      .immediateSize = sizeof(PassParams),
  };
  std::array<wgpu::ColorTargetState, 2> targets{};
  for (size_t i = 0; i < formats.size(); ++i) {
    targets[i].format = formats[i];
  }
  const wgpu::FragmentState fragment{
      .module = module,
      .entryPoint = entryPoint,
      .targetCount = formats.size(),
      .targets = targets.data(),
  };
  const wgpu::DepthStencilState depth{
      .format = depthFormat,
      .depthWriteEnabled = true,
      .depthCompare = wgpu::CompareFunction::Always,
  };
  const wgpu::RenderPipelineDescriptor descriptor{
      .label = entryPoint,
      .layout = g_device.CreatePipelineLayout(&layoutDescriptor),
      .vertex = {.module = module, .entryPoint = "vs_main"},
      .primitive = {.topology = wgpu::PrimitiveTopology::TriangleList},
      .depthStencil = depthFormat != wgpu::TextureFormat::Undefined ? &depth : nullptr,
      .fragment = &fragment,
  };
  return g_device.CreateRenderPipeline(&descriptor);
}

void create_pipelines() {
  auto& r = s_resources;
  if (r.joinPipeline) {
    return;
  }
  const wgpu::SamplerDescriptor samplerDescriptor{
      .label = "DLSS picture sampler",
      .addressModeU = wgpu::AddressMode::ClampToEdge,
      .addressModeV = wgpu::AddressMode::ClampToEdge,
      .magFilter = wgpu::FilterMode::Linear,
      .minFilter = wgpu::FilterMode::Linear,
  };
  r.sampler = g_device.CreateSampler(&samplerDescriptor);
  wgpu::ShaderSourceWGSL source{};
  source.code = ShaderSource;
  const wgpu::ShaderModuleDescriptor moduleDescriptor{.nextInChain = &source, .label = "DLSS passes"};
  const auto module = g_device.CreateShaderModule(&moduleDescriptor);
  r.guidesLayout = make_layout(std::array{
      texture_entry(0, wgpu::TextureSampleType::Depth),
      texture_entry(1, wgpu::TextureSampleType::UnfilterableFloat),
  });
  r.pictureLayout = make_layout(std::array{texture_entry(0, wgpu::TextureSampleType::Float), sampler_entry(1)});
  r.joinLayout = make_layout(std::array{
      texture_entry(0, wgpu::TextureSampleType::Float),
      sampler_entry(1),
      texture_entry(2, wgpu::TextureSampleType::Float),
      texture_entry(3, wgpu::TextureSampleType::Depth),
  });
  r.composeLayout = make_layout(std::array{
      texture_entry(0, wgpu::TextureSampleType::Float),
      texture_entry(1, wgpu::TextureSampleType::Float),
      texture_entry(2, wgpu::TextureSampleType::Float),
      texture_entry(3, wgpu::TextureSampleType::Float),
  });
  r.guidesPipeline = make_pipeline(module, r.guidesLayout, "fs_guides",
                                   std::array{wgpu::TextureFormat::R32Float, wgpu::TextureFormat::RG16Float});
  r.picturePipeline = make_pipeline(module, r.pictureLayout, "fs_picture", std::array{wgpu::TextureFormat::RGBA8Unorm});
  r.coveragePipeline = make_pipeline(module, r.pictureLayout, "fs_coverage", std::array{wgpu::TextureFormat::R8Unorm});
  const auto pictureFormat = webgpu::g_graphicsConfig.surfaceConfiguration.format;
  r.joinPipeline =
      make_pipeline(module, r.joinLayout, "fs_join", std::array{pictureFormat}, webgpu::g_graphicsConfig.depthFormat);
  r.composePipeline = make_pipeline(module, r.composeLayout, "fs_compose", std::array{pictureFormat});
}

webgpu::TextureWithSampler create_coverage_texture(dlss::Size extent) {
  const wgpu::Extent3D size{extent.width, extent.height, 1};
  const wgpu::TextureDescriptor descriptor{
      .label = "Overlay coverage at the picture's size",
      .usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding,
      .size = size,
      .format = wgpu::TextureFormat::R8Unorm,
  };
  auto texture = g_device.CreateTexture(&descriptor);
  auto view = texture.CreateView();
  return {.texture = std::move(texture), .view = std::move(view), .size = size, .format = descriptor.format};
}

void create_bind_groups() {
  auto& r = s_resources;
  const auto& scene = webgpu::g_sceneBuffers;
  r.guides = make_bind_group(r.guidesLayout, std::array{
                                                 wgpu::BindGroupEntry{.binding = 0, .textureView = scene.depth.view},
                                                 wgpu::BindGroupEntry{.binding = 1, .textureView = scene.motion.view},
                                             });
  const auto join = [&](const wgpu::TextureView& picture) {
    return make_bind_group(r.joinLayout, std::array{
                                             wgpu::BindGroupEntry{.binding = 0, .textureView = picture},
                                             wgpu::BindGroupEntry{.binding = 1, .sampler = r.sampler},
                                             wgpu::BindGroupEntry{.binding = 2, .textureView = scene.color.view},
                                             wgpu::BindGroupEntry{.binding = 3, .textureView = scene.depth.view},
                                         });
  };
  r.sceneColor = make_picture_bind_group(scene.color.view);
  r.joinPlain = join(scene.color.view);
  r.joinUpscaled = state().upscaling ? join(dlss::view(dlss::Texture::Upscaled)) : wgpu::BindGroup{};
  r.coverage =
      webgpu::g_overlayCoverage.view ? make_picture_bind_group(webgpu::g_overlayCoverage.view) : wgpu::BindGroup{};
}

void release_frame_resources() {
  auto& r = s_resources;
  r.withoutOverlay = {};
  r.overlayCoverage = {};
  r.composed = {};
  r.scaledPicture = {};
  r.compose = {};
  r.guides = {};
  r.sceneColor = {};
  r.joinUpscaled = {};
  r.joinPlain = {};
  r.coverage = {};
  gx::release_motion_bind_group();
}

struct FullscreenPass {
  const char* label;
  const wgpu::RenderPipeline& pipeline;
  const wgpu::BindGroup& bindGroup;
  PassParams params;
  // Drawn part of the targets.
  Vec2<uint32_t> size;
  std::array<wgpu::TextureView, 2> targets;
  wgpu::TextureView depth;
};

void encode(const wgpu::CommandEncoder& cmd, const FullscreenPass& pass) {
  std::array<wgpu::RenderPassColorAttachment, 2> attachments{};
  size_t count = 0;
  for (const auto& target : pass.targets) {
    if (target) {
      attachments[count++] = {
          .view = target,
          .loadOp = wgpu::LoadOp::Clear,
          .storeOp = wgpu::StoreOp::Store,
      };
    }
  }
  const wgpu::RenderPassDepthStencilAttachment depth{
      .view = pass.depth,
      .depthLoadOp = wgpu::LoadOp::Clear,
      .depthStoreOp = wgpu::StoreOp::Store,
      .depthClearValue = 0.f,
  };
  const wgpu::RenderPassDescriptor descriptor{
      .label = pass.label,
      .colorAttachmentCount = count,
      .colorAttachments = attachments.data(),
      .depthStencilAttachment = pass.depth ? &depth : nullptr,
  };
  const auto encoder = cmd.BeginRenderPass(&descriptor);
  encoder.SetPipeline(pass.pipeline);
  encoder.SetBindGroup(0, pass.bindGroup);
  encoder.SetImmediates(0, &pass.params, sizeof(pass.params));
  encoder.SetViewport(0.f, 0.f, static_cast<float>(pass.size.x), static_cast<float>(pass.size.y), 0.f, 1.f);
  encoder.SetScissorRect(0, 0, pass.size.x, pass.size.y);
  encoder.Draw(3);
  encoder.End();
}

float ratio(uint32_t from, uint32_t to) noexcept { return static_cast<float>(from) / static_cast<float>(to); }

// Depth and motion, as DLSS wants them: depth over the scene's own range, motion in pixels of the texture it is in.
void encode_guides(const wgpu::CommandEncoder& cmd) {
  const auto& s = state();
  const auto guides = dlss::active().guides;
  encode(cmd, {
                  .label = "DLSS depth and motion",
                  .pipeline = s_resources.guidesPipeline,
                  .bindGroup = s_resources.guides,
                  .params = {.scaleX = ratio(s.scene.visible.x, guides.width),
                             .scaleY = ratio(s.scene.visible.y, guides.height),
                             .depthScale = 1.f / (1.f - scene_depth_start())},
                  .size = {guides.width, guides.height},
                  .targets = {dlss::view(dlss::Texture::Depth), dlss::view(dlss::Texture::Motion)},
              });
}

void encode_picture(const wgpu::CommandEncoder& cmd, const char* label, const wgpu::BindGroup& source,
                    PassParams params, Vec2<uint32_t> size, dlss::Texture target) {
  encode(cmd, {
                  .label = label,
                  .pipeline = s_resources.picturePipeline,
                  .bindGroup = source,
                  .params = params,
                  .size = size,
                  .targets = {dlss::view(target)},
              });
}

void submit(wgpu::CommandEncoder& cmd, uint32_t sharedTextures) {
  const auto commands = cmd.Finish();
  dlss::begin_access(sharedTextures);
  g_queue.Submit(1, &commands);
  dlss::end_access(sharedTextures);
  constexpr wgpu::CommandEncoderDescriptor descriptor{.label = "DLSS continuation"};
  cmd = g_device.CreateCommandEncoder(&descriptor);
}

constexpr uint32_t GuideTextures = dlss::bit(dlss::Texture::Depth) | dlss::bit(dlss::Texture::Motion);
constexpr uint32_t SceneTextures = GuideTextures | dlss::bit(dlss::Texture::SceneColor);

void evaluate_scene(const wgpu::CommandBuffer& commands, dlss::SceneInfo info, bool reset) {
  dlss::begin_access(SceneTextures);
  g_queue.Submit(1, &commands);
  dlss::end_access(SceneTextures);
  info.reset = reset || !s_sceneHistory;
  s_sceneHistory = dlss::upscale(info);
  if (s_sceneHistory) {
    return;
  }
  // The commands that show the result exist already: give them the plainly enlarged scene. The next frame starts
  // without Super Resolution.
  s_upscaleFailed.store(true, std::memory_order_release);
  const auto& s = state();
  auto cmd = g_device.CreateCommandEncoder();
  encode_picture(cmd, "Scene without DLSS", s_resources.sceneColor,
                 {.pictureScaleX = ratio(s.scene.visible.x, s.output.visible.x) / static_cast<float>(s.scene.target.x),
                  .pictureScaleY = ratio(s.scene.visible.y, s.output.visible.y) / static_cast<float>(s.scene.target.y)},
                 s.output.visible, dlss::Texture::Upscaled);
  submit(cmd, dlss::bit(dlss::Texture::Upscaled));
}

AuroraDlssStatus status_of(bool requested, bool running, dlss::Problem problem) noexcept {
  if (!requested) {
    return AURORA_DLSS_STATUS_OFF;
  }
  switch (problem) {
  case dlss::Problem::None:
    return running ? AURORA_DLSS_STATUS_ACTIVE : AURORA_DLSS_STATUS_ERROR;
  case dlss::Problem::LibraryMissing:
    return AURORA_DLSS_STATUS_LIBRARY_MISSING;
  case dlss::Problem::DriverTooOld:
    return AURORA_DLSS_STATUS_DRIVER_TOO_OLD;
  case dlss::Problem::GpuSchedulingOff:
    return AURORA_DLSS_STATUS_GPU_SCHEDULING_OFF;
  case dlss::Problem::NotSupported:
    return AURORA_DLSS_STATUS_UNSUPPORTED;
  case dlss::Problem::Failed:
    break;
  }
  return AURORA_DLSS_STATUS_ERROR;
}

PlanInput requested_input() {
  const auto efb = vi::configured_fb_size();
  const auto visibleEfb = vi::visible_fb_size();
  const auto framebuffer = webgpu::framebuffer_size();
  const auto& surface = webgpu::g_graphicsConfig.surfaceConfiguration;
  PlanInput input{
      .mode = static_cast<dlss::Mode>(s_requestedMode.load(std::memory_order_acquire)),
      .generatedFrames = s_requestedGeneratedFrames.load(std::memory_order_acquire),
      .efb = efb,
      .visibleEfb = visibleEfb,
      .framebuffer = framebuffer,
  };
  float aspect = 0.f;
  const auto viewport = window::get_present_aspect_ratio(aspect)
                            ? webgpu::calculate_present_viewport_for_aspect(surface.width, surface.height, aspect)
                            : webgpu::calculate_present_viewport(
                                  surface.width, surface.height,
                                  static_cast<uint32_t>(static_cast<uint64_t>(framebuffer.x) * visibleEfb.x / efb.x),
                                  static_cast<uint32_t>(static_cast<uint64_t>(framebuffer.y) * visibleEfb.y / efb.y));
  input.picture = {static_cast<uint32_t>(viewport.width), static_cast<uint32_t>(viewport.height)};
  return input;
}

bool usable(const PlanInput& input) noexcept {
  return input.picture.x != 0 && input.picture.y != 0 && input.visibleEfb.x != 0 && input.visibleEfb.y != 0 &&
         input.framebuffer.x != 0 && input.framebuffer.y != 0 && scene_depth_start() < 1.f &&
         webgpu::g_graphicsConfig.msaaSamples == 1 && !webgpu::g_graphicsConfig.normalBuffer;
}
} // namespace

namespace {
// Draws whose pipeline is still compiling may be left out, and every draw of the scene needs a new one for the motion
// target. So these are compiled first, while the game goes on without DLSS. True once they are ready.
bool pipelines_ready(const PlanInput& input) {
  constexpr auto LongestWait = std::chrono::minutes{2};
  if (s_prepared || state().active) {
    return true;
  }
  const std::array wanted{input.mode != dlss::Mode::Off, input.generatedFrames != 0};
  if (!s_preparing || wanted != s_preparingFor) {
    s_preparingFor = wanted;
    s_preparingOutcome = dlss::check(wanted[0], wanted[1]);
  }
  const bool superResolution = wanted[0] && s_preparingOutcome.superResolution == dlss::Problem::None;
  const bool frameGeneration = wanted[1] && s_preparingOutcome.frameGeneration == dlss::Problem::None;
  if (!superResolution && !frameGeneration) {
    // Nothing can run; applying the settings reports why.
    return true;
  }
  if (!s_preparing) {
    Log.info("Compiling the scene's pipelines for DLSS");
    // Those of the passes here first: once the others are ready, what has not been used by then goes out of the cache.
    create_pipelines();
    prepare_pipelines(scene_render_target_layout(true));
    s_preparing = true;
    s_preparingSince = std::chrono::steady_clock::now();
  }
  if (aurora_get_queued_pipeline_count() == 0 || std::chrono::steady_clock::now() - s_preparingSince > LongestWait) {
    s_preparing = false;
    s_prepared = true;
    Log.info("The scene's pipelines for DLSS are ready");
    return true;
  }
  std::lock_guard lock{s_infoMutex};
  s_info.superResolution =
      superResolution ? AURORA_DLSS_STATUS_PREPARING : status_of(wanted[0], false, s_preparingOutcome.superResolution);
  s_info.frameGeneration =
      frameGeneration ? AURORA_DLSS_STATUS_PREPARING : status_of(wanted[1], false, s_preparingOutcome.frameGeneration);
  return false;
}
void stop() {
  gfx::gpu_synchronize();
  release_frame_resources();
  detail::g_state = {};
  dlss::configure({});
  webgpu::remove_framebuffer_layers();
  // Back at the sizes that ran before, everything has to be applied again all the same.
  s_applied.framebufferGeneration = 0;
}
} // namespace

void apply_settings() {
  const bool requested = s_requestedMode.load(std::memory_order_acquire) != AURORA_DLSS_OFF ||
                         s_requestedGeneratedFrames.load(std::memory_order_acquire) != 0;
  if (!requested && !state().active) {
    s_applied.valid = false;
    s_upscaleFailed.store(false, std::memory_order_relaxed);
    s_generationFailed.store(false, std::memory_order_relaxed);
    std::lock_guard lock{s_infoMutex};
    s_info.superResolution = AURORA_DLSS_STATUS_OFF;
    s_info.frameGeneration = AURORA_DLSS_STATUS_OFF;
    return;
  }
  const auto input = requested_input();
  s_steadyFrames = input == s_lastInput ? s_steadyFrames + 1 : 0;
  s_lastInput = input;
  const bool changed = !s_applied.valid || !(s_applied.input == input) ||
                       s_applied.framebufferGeneration != webgpu::framebuffer_generation();
  const bool upscaleFailed = s_upscaleFailed.load(std::memory_order_acquire);
  const bool generationFailed = s_generationFailed.load(std::memory_order_acquire);
  if (!changed && !(upscaleFailed && state().upscaling) && !(generationFailed && state().generatedFrames != 0)) {
    return;
  }

  const auto& last = s_applied.input;
  if (s_applied.valid && s_steadyFrames < SteadyFrames &&
      (last.picture != input.picture || last.framebuffer != input.framebuffer)) {
    if (state().active) {
      stop();
    }
    return;
  }
  if (!pipelines_ready(input)) {
    return;
  }

  gfx::gpu_synchronize();
  release_frame_resources();
  auto& s = detail::g_state;
  s = {};
  dlss::Outcome outcome;
  PlanInput wanted = input;
  if (changed) {
    s_upscaleFailed.store(false, std::memory_order_relaxed);
    s_generationFailed.store(false, std::memory_order_relaxed);
  } else {
    if (upscaleFailed) {
      wanted.mode = dlss::Mode::Off;
      outcome.superResolution = dlss::Problem::Failed;
    }
    if (generationFailed) {
      wanted.generatedFrames = 0;
      outcome.frameGeneration = dlss::Problem::Failed;
    }
  }
  if (!usable(wanted)) {
    wanted.mode = dlss::Mode::Off;
    wanted.generatedFrames = 0;
  }
  Plan plan = make_plan(wanted);
  while (true) {
    const auto result = dlss::configure(plan.setup);
    if (!result.detail.empty()) {
      outcome.detail = result.detail;
      Log.warn("{}", result.detail);
    }
    const bool lostUpscaling = result.superResolution != dlss::Problem::None;
    const bool lostGeneration = result.frameGeneration != dlss::Problem::None;
    if (!lostUpscaling && !lostGeneration) {
      break;
    }
    // Sizes depend on what runs, so plan again without the feature that cannot.
    if (lostUpscaling) {
      outcome.superResolution = result.superResolution;
      wanted.mode = dlss::Mode::Off;
    }
    if (lostGeneration) {
      outcome.frameGeneration = result.frameGeneration;
      wanted.generatedFrames = 0;
    }
    plan = make_plan(wanted);
  }

  const auto& ready = dlss::active();
  s.upscaling = ready.mode != dlss::Mode::Off;
  s.generatedFrames = ready.generatedFrames;
  s.active = ready.any();
  s.scene = plan.scene;
  s.output = plan.output;
  s.mipBias = s.upscaling ? plan.mipBias : 0.f;
  s.jitterPhases = plan.jitterPhases;
  if (s.active) {
    const uint32_t framebufferBefore = webgpu::framebuffer_generation();
    webgpu::push_error_scopes();
    webgpu::set_framebuffer_layers(plan.output.target, plan.scene.target, s.generatedFrames != 0);
    create_pipelines();
    create_bind_groups();
    if (s.generatedFrames != 0) {
      s_resources.withoutOverlay = webgpu::create_render_texture(plan.output.target.x, plan.output.target.y, false);
      s_resources.overlayCoverage = create_coverage_texture(ready.picture);
      s_resources.composed = webgpu::create_render_texture(ready.picture.width, ready.picture.height, false);
    }
    if (!webgpu::pop_error_scopes("Creating the framebuffers for DLSS")) {
      // Most likely there was not enough memory. The status then says that it could not be started.
      release_frame_resources();
      s = {};
      dlss::configure({});
      if (webgpu::framebuffer_generation() != framebufferBefore) {
        // The framebuffer is new too, so it may be what failed. Without a size it is made once more.
        webgpu::g_frameBuffer = {};
      }
      webgpu::remove_framebuffer_layers();
    }
  } else {
    webgpu::remove_framebuffer_layers();
  }
  s_sceneHistory = false;
  s_generationHistory = false;
  s_generationBudget = GenerationBudget{s.generatedFrames};
  s_applied = {.input = input, .framebufferGeneration = webgpu::framebuffer_generation(), .valid = true};

  std::lock_guard lock{s_infoMutex};
  s_info = {
      .superResolution = status_of(input.mode != dlss::Mode::Off, s.upscaling, outcome.superResolution),
      .frameGeneration = status_of(input.generatedFrames != 0, s.generatedFrames != 0, outcome.frameGeneration),
      .renderWidth = s.scene.visible.x,
      .renderHeight = s.scene.visible.y,
      .outputWidth = s.output.visible.x,
      .outputHeight = s.output.visible.y,
      .generatedFrames = s.generatedFrames,
      .maxGeneratedFrames = dlss::max_generated_frames(),
  };
}

void shutdown() noexcept {
  release_frame_resources();
  s_resources = {};
  detail::g_state = {};
  s_applied = {};
  s_preparing = false;
  s_prepared = false;
  dlss::shutdown();
}

void begin_encoding() {
  const auto& s = state();
  s_jitter = s.upscaling ? jitter_offset(s_jitterIndex++, s.jitterPhases) : Vec2<float>{};
  if (s.active) {
    s_jitterSlot = gx::set_scene_jitter(s_jitter, 0.f);
  }
  s_previousWeight = std::max(s_previousWeight - 1.f, -1.f);
  s_firstPicture = true;
}

namespace {
// How much of the way from the previous frame to the moment `weight` the last picture had already made.
float way_made(float weight) noexcept {
  constexpr float SmallestWeight = 1e-3f;
  return s_previousWeight / std::max(weight, SmallestWeight);
}
} // namespace

void begin_replay(float weight) {
  const auto& s = state();
  if (s.upscaling) {
    s_jitter = jitter_offset(s_jitterIndex++, s.jitterPhases);
    // Motion reaches back to the previous rendered picture, but the last one DLSS saw may be a repetition in between.
    gx::set_scene_jitter(s_jitter, way_made(weight));
  }
}

void encode_join(wgpu::CommandEncoder& cmd, gfx::detail::FramePacket& packet, float replayWeight) {
  const auto& s = state();
  auto& frame = packet.temporalFrame;
  const bool upscale = s.upscaling && frame.scene;
  if (frame.scene) {
    encode_guides(cmd);
  }
  const Vec2<float> toPicture{1.f / static_cast<float>(s.scene.target.x), 1.f / static_cast<float>(s.scene.target.y)};
  if (upscale) {
    encode_picture(cmd, "DLSS scene color", s_resources.sceneColor,
                   {.pictureScaleX = toPicture.x, .pictureScaleY = toPicture.y}, s.scene.visible,
                   dlss::Texture::SceneColor);
    const dlss::SceneInfo info{.jitterX = s_jitter.x, .jitterY = s_jitter.y};
    const auto commands = cmd.Finish();
    if (replayWeight >= 0.f) {
      evaluate_scene(commands, info, frame.reset && s_firstPicture);
      s_previousWeight = replayWeight;
      s_firstPicture = false;
    } else {
      // Encoded while the frame is still being recorded: its data is not ready to submit yet.
      frame.parts.push_back({.commands = commands, .info = info});
    }
    constexpr wgpu::CommandEncoderDescriptor descriptor{.label = "Frame encoder after DLSS"};
    cmd = g_device.CreateCommandEncoder(&descriptor);
  }
  // Without 3D the prediction was wrong and the whole framebuffer counts, not only what the display copy shows.
  const PassParams params{
      .scaleX = ratio(s.scene.visible.x, s.output.visible.x),
      .scaleY = ratio(s.scene.visible.y, s.output.visible.y),
      .pictureScaleX = upscale ? 1.f / static_cast<float>(s.output.visible.x)
                               : ratio(s.scene.visible.x, s.output.visible.x) * toPicture.x,
      .pictureScaleY = upscale ? 1.f / static_cast<float>(s.output.visible.y)
                               : ratio(s.scene.visible.y, s.output.visible.y) * toPicture.y,
  };
  encode(cmd, {
                  .label = "Scene under the 2D layers",
                  .pipeline = s_resources.joinPipeline,
                  .bindGroup = upscale ? s_resources.joinUpscaled : s_resources.joinPlain,
                  .params = params,
                  .size = frame.scene ? s.output.visible : s.output.target,
                  .targets = {webgpu::g_frameBuffer.view},
                  .depth = webgpu::g_depthBuffer.view,
              });
  if (s.generatedFrames != 0 && frame.scene) {
    const wgpu::TexelCopyTextureInfo source{.texture = webgpu::g_frameBuffer.texture};
    const wgpu::TexelCopyTextureInfo destination{.texture = s_resources.withoutOverlay.texture};
    const wgpu::Extent3D size = webgpu::g_frameBuffer.size;
    cmd.CopyTextureToTexture(&source, &destination, &size);
  }
}

void encode_copy_without_overlay(const wgpu::CommandEncoder& cmd, const tex_copy_conv::ConvRequest& request,
                                 const TextureHandle& destination) {
  auto copy = request;
  copy.srcView = s_resources.withoutOverlay.view;
  copy.dst = destination;
  tex_copy_conv::blit(cmd, copy);

  const auto& output = state().output;
  const auto size = dlss::active().picture;
  encode(cmd,
         {
             .label = "DLSS overlay coverage",
             .pipeline = s_resources.coveragePipeline,
             .bindGroup = s_resources.coverage,
             .params = {.pictureScaleX = ratio(output.visible.x, size.width) / static_cast<float>(output.target.x),
                        .pictureScaleY = ratio(output.visible.y, size.height) / static_cast<float>(output.target.y)},
             .size = {size.width, size.height},
             .targets = {s_resources.overlayCoverage.view},
         });
}

namespace {
// The finished picture with and without its 2D layers, at the size it has in the window: the former to put the layers
// back from, the latter for DLSS.
void encode_pictures(wgpu::CommandEncoder& cmd, const webgpu::TextureWithSampler& picture,
                     const webgpu::TextureWithSampler& withoutOverlay) {
  auto& r = s_resources;
  const auto size = dlss::active().picture;
  const PassParams params{.pictureScaleX = 1.f / static_cast<float>(size.width),
                          .pictureScaleY = 1.f / static_cast<float>(size.height)};
  const auto encode_input = [&](const webgpu::TextureWithSampler& source) {
    encode_picture(cmd, "DLSS picture", make_picture_bind_group(source.view), params, {size.width, size.height},
                   dlss::Texture::Picture);
  };
  wgpu::TextureView finished = picture.view;
  if (picture.size.width == size.width && picture.size.height == size.height) {
    encode_input(withoutOverlay);
  } else {
    // As the finished picture gets to the window, or it would look different from the ones in between.
    const webgpu::Viewport window{0.f, 0.f, static_cast<float>(size.width), static_cast<float>(size.height), 0.f, 1.f};
    encode_input(webgpu::resample_present_source(cmd, window, withoutOverlay));
    const auto& scaled = webgpu::resample_present_source(cmd, window, picture);
    if (!r.scaledPicture.texture) {
      r.scaledPicture = webgpu::create_render_texture(size.width, size.height, false);
    }
    const wgpu::TexelCopyTextureInfo from{.texture = scaled.texture};
    const wgpu::TexelCopyTextureInfo to{.texture = r.scaledPicture.texture};
    cmd.CopyTextureToTexture(&from, &to, &r.scaledPicture.size);
    finished = r.scaledPicture.view;
  }
  r.compose = make_bind_group(
      r.composeLayout, std::array{
                           wgpu::BindGroupEntry{.binding = 0, .textureView = finished},
                           wgpu::BindGroupEntry{.binding = 1, .textureView = dlss::view(dlss::Texture::Picture)},
                           wgpu::BindGroupEntry{.binding = 2, .textureView = dlss::view(dlss::Texture::Generated)},
                           wgpu::BindGroupEntry{.binding = 3, .textureView = r.overlayCoverage.view},
                       });
}
} // namespace

void finish_replay(wgpu::CommandEncoder& cmd, const gfx::detail::FramePacket& packet) {
  if (state().upscaling && packet.temporalFrame.layered && packet.temporalFrame.scene) {
    submit(cmd, dlss::bit(dlss::Texture::Upscaled));
  }
}

void submit_scene(gfx::detail::FramePacket& packet) {
  auto& frame = packet.temporalFrame;
  // Only now is it known which moment the frame itself shows, and which one was shown last.
  const float weight = packet.pictures.empty() ? 1.f : packet.pictures.back().weight;
  for (const auto& part : frame.parts) {
    if (s_previousWeight != 0.f) {
      gx::change_scene_jitter(s_jitterSlot, {part.info.jitterX, part.info.jitterY}, way_made(weight));
    }
    evaluate_scene(part.commands, part.info, frame.reset && s_firstPicture);
    s_firstPicture = false;
  }
  if (!frame.parts.empty()) {
    s_previousWeight = weight;
  }
  frame.parts.clear();
}

uint32_t generation_count() noexcept { return state().generatedFrames != 0 ? s_generationBudget.count() : 0; }

uint32_t finish_frame(gfx::detail::FramePacket& packet, wgpu::CommandEncoder& cmd,
                      const webgpu::TextureWithSampler& picture, Generation generation) {
  const auto& s = state();
  if (!s.active) {
    return 0;
  }
  auto& frame = packet.temporalFrame;
  const bool scene = frame.layered && frame.scene;
  s_upscaledLastFrame.store(scene && s.upscaling, std::memory_order_relaxed);
  if (!scene) {
    s_sceneHistory = false;
    s_generationHistory = false;
    s_generatedLastFrame.store(false, std::memory_order_relaxed);
    return 0;
  }
  submit_scene(packet);

  if (s_generationHistory && generation != Generation::None) {
    s_generationBudget.note(generation == Generation::Wanted && dlss::generated_all());
  }
  s_followedViews.clear();
  if (generation == Generation::Wanted && s.generatedFrames != 0 && !frame.sceneAfterJoin &&
      frame.pictureWithoutOverlay != nullptr) {
    const Vec2<float> visible{static_cast<float>(s.scene.visible.x) / s.scene.scale.x,
                              static_cast<float>(s.scene.visible.y) / s.scene.scale.y};
    s_followedViews = views_to_follow(frame.views, visible, dlss::active().picture, dlss::active().guides);
  }
  const bool generating = !s_followedViews.empty();
  uint32_t textures = s.upscaling ? dlss::bit(dlss::Texture::Upscaled) : GuideTextures;
  if (generating) {
    encode_pictures(cmd, picture,
                    {.texture = frame.pictureWithoutOverlay->texture,
                     .view = frame.pictureWithoutOverlay->sampleTextureView,
                     .size = picture.size,
                     .format = picture.format,
                     .sampler = picture.sampler});
    textures |= dlss::bit(dlss::Texture::Picture);
  }
  submit(cmd, textures);
  if (!generating) {
    s_generationHistory = false;
    if (generation != Generation::TooLate) {
      s_generatedLastFrame.store(false, std::memory_order_relaxed);
    }
    return 0;
  }
  const bool reset = frame.reset || !s_generationHistory;
  s_generationHistory = true;
  s_generatedLastFrame.store(true, std::memory_order_relaxed);
  if (!reset) {
    s_generationCount = s_generationBudget.count();
    return s_generationCount;
  }
  // Nothing lies between two unrelated pictures. One is made all the same, for DLSS to see this frame.
  if (!dlss::generate(1, 1, s_followedViews, true, packet.frameId)) {
    s_generationFailed.store(true, std::memory_order_release);
  }
  return 0;
}

bool generate_picture(const gfx::detail::FramePacket& packet, uint32_t index) {
  if (!dlss::generate(index + 1, s_generationCount, s_followedViews, false, packet.frameId)) {
    s_generationFailed.store(true, std::memory_order_release);
    return false;
  }
  return true;
}

constexpr uint32_t ComposeTextures = dlss::bit(dlss::Texture::Picture) | dlss::bit(dlss::Texture::Generated);

const webgpu::TextureWithSampler& encode_generated_picture(const wgpu::CommandEncoder& cmd) {
  const auto& composed = s_resources.composed;
  dlss::begin_access(ComposeTextures);
  encode(cmd, {
                  .label = "Generated picture under the 2D layers",
                  .pipeline = s_resources.composePipeline,
                  .bindGroup = s_resources.compose,
                  .size = {composed.size.width, composed.size.height},
                  .targets = {composed.view},
              });
  return composed;
}

void end_generated_picture() { dlss::end_access(ComposeTextures); }
} // namespace aurora::gfx::temporal

void aurora_set_dlss_mode(AuroraDlssMode mode) {
  aurora::gfx::temporal::s_requestedMode.store(mode, std::memory_order_release);
  // Another amount of work for each picture.
  aurora::gfx::presentation::reset_picture_budget();
}

AuroraDlssMode aurora_get_dlss_mode() { return aurora::gfx::temporal::s_requestedMode.load(std::memory_order_acquire); }

void aurora_set_dlss_generated_frames(uint32_t count) {
  aurora::gfx::temporal::s_requestedGeneratedFrames.store(count, std::memory_order_release);
}

uint32_t aurora_get_dlss_generated_frames() {
  return aurora::gfx::temporal::s_requestedGeneratedFrames.load(std::memory_order_acquire);
}

uint32_t aurora_get_dlss_expected_generated_frames() {
  AuroraDlssInfo info{};
  aurora_get_dlss_info(&info);
  switch (info.frameGeneration) {
  // Not wanted, or not tried yet.
  case AURORA_DLSS_STATUS_OFF:
  case AURORA_DLSS_STATUS_ACTIVE:
  case AURORA_DLSS_STATUS_WAITING:
  case AURORA_DLSS_STATUS_PREPARING:
    return aurora_dlss_possible() ? aurora_get_dlss_generated_frames() : 0;
  default:
    return 0;
  }
}

bool aurora_dlss_possible() { return aurora::webgpu::dlss::possible(); }

bool aurora_dlss_installed() {
  return aurora::webgpu::dlss::installed(aurora::webgpu::g_backendType, aurora::webgpu::g_adapterInfo.vendorID);
}

void aurora_get_dlss_info(AuroraDlssInfo* info) {
  using namespace aurora::gfx::temporal;
  if (info == nullptr) {
    return;
  }
  std::lock_guard lock{s_infoMutex};
  *info = s_info;
  if (info->superResolution == AURORA_DLSS_STATUS_ACTIVE && !s_upscaledLastFrame.load(std::memory_order_relaxed)) {
    info->superResolution = AURORA_DLSS_STATUS_WAITING;
  }
  if (info->frameGeneration == AURORA_DLSS_STATUS_ACTIVE && !s_generatedLastFrame.load(std::memory_order_relaxed)) {
    info->frameGeneration = AURORA_DLSS_STATUS_WAITING;
  }
}

void aurora_set_scene_layout(float depthStart, float unitsPerMeter) {
  aurora::gfx::temporal::detail::g_sceneDepthStart = depthStart;
  aurora::gfx::temporal::detail::g_unitsPerMeter = unitsPerMeter;
}

bool aurora_exit_needs_termination() { return aurora::webgpu::dlss::in_process(); }
