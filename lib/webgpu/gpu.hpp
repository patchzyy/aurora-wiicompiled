#pragma once

#include <aurora/aurora.h>
#include <aurora/math.hpp>

#include "wgpu.hpp"

#include <array>
#include <cstdint>
#include <string_view>

struct SDL_Window;

namespace aurora::webgpu {
inline constexpr wgpu::TextureFormat NormalBufferFormat = wgpu::TextureFormat::RGB10A2Unorm;
inline constexpr wgpu::TextureFormat MotionBufferFormat = wgpu::TextureFormat::RG16Float;

struct GraphicsConfig {
  wgpu::SurfaceConfiguration surfaceConfiguration;
  wgpu::TextureFormat depthFormat;
  uint32_t msaaSamples;
  uint16_t textureAnisotropy;
  bool normalBuffer = false;
};
struct TextureWithSampler {
  wgpu::Texture texture;
  wgpu::TextureView view;
  wgpu::Extent3D size;
  wgpu::TextureFormat format;
  wgpu::Sampler sampler;
};
// Framebuffer the 3D scene is drawn into while DLSS runs; the other one then gets the finished picture.
struct SceneBuffers {
  TextureWithSampler color;
  TextureWithSampler depth;
  TextureWithSampler motion;
  // Motion of a picture the game has copied out of the framebuffer, to draw it back later.
  TextureWithSampler copiedMotion;
};
struct Viewport {
  float left;
  float top;
  float width;
  float height;
  float znear;
  float zfar;

  bool operator==(const Viewport& rhs) const {
    return left == rhs.left && top == rhs.top && width == rhs.width && height == rhs.height && znear == rhs.znear &&
           zfar == rhs.zfar;
  }
  bool operator!=(const Viewport& rhs) const { return !(*this == rhs); }
};

extern wgpu::Device g_device;
extern wgpu::Queue g_queue;
extern wgpu::Surface g_surface;
extern wgpu::BackendType g_backendType;
extern GraphicsConfig g_graphicsConfig;
extern TextureWithSampler g_frameBuffer;
extern TextureWithSampler g_frameBufferResolved;
extern TextureWithSampler g_depthBuffer;
extern TextureWithSampler g_normalBuffer;
extern SceneBuffers g_sceneBuffers;
// How much the 2D layers cover of each pixel of the framebuffer; only with DLSS Frame Generation.
extern TextureWithSampler g_overlayCoverage;
extern wgpu::RenderPipeline g_CopyPipeline;
extern wgpu::RenderPipeline g_CopyDimmedPipeline;
extern wgpu::RenderPipeline g_CopyPremultipliedAlphaPipeline;
extern wgpu::BindGroup g_CopyBindGroup;
extern wgpu::Instance g_instance;
extern wgpu::AdapterInfo g_adapterInfo;
extern bool g_hasCoreFeatures;
extern bool g_bcTexturesSupported;
extern bool g_astcTexturesSupported;
extern bool g_textureComponentSwizzleSupported;
extern bool g_dualSourceBlendingSupported;

bool initialize(AuroraBackend backend, bool allowCpu);
void shutdown();
void release_surface() noexcept;
// Forgets a surface that reported an error, without unconfiguring it, under the surface lock.
void drop_surface() noexcept;
// Name of a software adapter that initialize() skipped, or empty when a hardware adapter was found.
std::string_view ignored_cpu_adapter() noexcept;
bool refresh_surface(bool recreate = true);
void resize_swapchain(uint32_t width, uint32_t height, uint32_t nativeWidth, uint32_t nativeHeight, bool force = false);
TextureWithSampler create_render_texture(uint32_t width, uint32_t height, bool multisampled);
// Size the framebuffer has while DLSS does not run.
Vec2<uint32_t> framebuffer_size() noexcept;
// Changes whenever the framebuffers are created anew.
uint32_t framebuffer_generation() noexcept;
// Gives the framebuffer another size and adds one for the 3D scene, and takes both back. The render worker must be
// idle.
void set_framebuffer_layers(Vec2<uint32_t> output, Vec2<uint32_t> scene, bool overlayCoverage);
void remove_framebuffer_layers();
// Between these an error on this thread is reported and no more; one that nobody waits for ends the game. The second
// says whether all went well. `what` is what failed, for the log.
void push_error_scopes();
bool pop_error_scopes(const char* what);
bool enable_normal_buffer();
const TextureWithSampler& present_source() noexcept;
wgpu::BindGroup create_copy_bind_group(const TextureWithSampler& source);
void set_resampler(AuroraSampler sampler) noexcept;
AuroraSampler get_resampler() noexcept;
Viewport calculate_present_viewport(uint32_t surface_width, uint32_t surface_height, uint32_t content_width,
                                    uint32_t content_height) noexcept;
Viewport calculate_present_viewport_for_aspect(uint32_t surface_width, uint32_t surface_height,
                                               float content_aspect) noexcept;
const TextureWithSampler& resample_present_source(const wgpu::CommandEncoder& encoder, const Viewport& viewport,
                                                  const TextureWithSampler& source);
void draw_clear(const wgpu::RenderPassEncoder& pass, bool clearColor, bool clearAlpha, bool clearDepth,
                const Vec4<float>& clearColorValue, float clearDepthValue);

size_t load_from_cache(void const* key, size_t keySize, void* value, size_t valueSize, void* userdata);
void store_to_cache(void const* key, size_t keySize, void const* value, size_t valueSize, void* userdata);
void cache_prune();
void cache_shutdown();

} // namespace aurora::webgpu
