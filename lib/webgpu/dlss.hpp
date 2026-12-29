#pragma once

// DLSS Super Resolution and DLSS Frame Generation on the renderer's own Direct3D 12 device and queue.
//
// The picture stays with Dawn: small passes copy it into textures both sides can use, and the evaluations run in
// command lists of their own on Dawn's queue, between two of its submissions.

#include "wgpu.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace aurora::webgpu::dlss {
struct Size {
  uint32_t width = 0;
  uint32_t height = 0;

  bool operator==(const Size&) const = default;
};

struct Rect {
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t width = 0;
  uint32_t height = 0;

  bool operator==(const Rect&) const = default;
};

enum class Mode : uint8_t {
  Off,
  DLAA,
  Quality,
  Balanced,
  Performance,
  UltraPerformance,
};

// What is to run. All sizes are those of the visible picture.
struct Setup {
  // Super Resolution draws the scene at `render` and rebuilds it at `output`.
  Mode mode = Mode::Off;
  Size render;
  Size output;
  // Frame Generation makes this many pictures between two rendered ones, at the size they are presented in.
  uint32_t generatedFrames = 0;
  Size picture;
  // Size of the scene's depth and motion textures.
  Size guides;

  [[nodiscard]] bool any() const noexcept { return mode != Mode::Off || generatedFrames != 0; }
  bool operator==(const Setup&) const = default;
};

enum class Problem : uint8_t {
  None,
  // The feature library is neither in AuroraConfig::dlssPath nor next to the program.
  LibraryMissing,
  DriverTooOld,
  // Frame Generation needs "Hardware-accelerated GPU scheduling", which is off in Windows' settings.
  GpuSchedulingOff,
  // The card or the system cannot run this feature.
  NotSupported,
  Failed,
};

// Textures shared with NGX. Dawn may use one only between begin_access and end_access.
enum class Texture : uint8_t {
  // The scene as rendered: color (RGBA8), depth (R32F, 1 at the near plane, 0 far away) and motion (RG16F, pixels from
  // here to where the surface was in the previous picture).
  SceneColor,
  Depth,
  Motion,
  // The rebuilt scene, written by Super Resolution.
  Upscaled,
  // The finished picture as it is before its 2D layers (RGBA8), and one of these that Frame Generation has written.
  Picture,
  Generated,
  Count,
};
constexpr uint32_t bit(Texture texture) noexcept { return 1u << static_cast<uint32_t>(texture); }

// Whether DLSS can be offered at all: an NVIDIA card on Direct3D 12. Does not load anything.
bool possible() noexcept;
// Whether NVIDIA's libraries are there too, so that it can be switched on. The device then needs a feature for sharing
// textures, which can only be asked for when it is created; without the libraries it stays as it is.
bool installed(wgpu::BackendType backend, uint32_t vendorId);

struct Outcome {
  Problem superResolution = Problem::None;
  Problem frameGeneration = Problem::None;
  std::string detail;
};
// Starts NGX and reports whether the features can run here.
Outcome check(bool superResolution, bool frameGeneration);
// Prepares everything `setup` needs and releases what it does not. A feature that cannot run is reported and left out,
// so `active` may ask for less than `setup`. No other call may be running, and none of the textures in use by Dawn.
Outcome configure(const Setup& setup);
const Setup& active() noexcept;
// Pictures the card can generate between two rendered ones; 0 until NGX has been started.
uint32_t max_generated_frames() noexcept;

const wgpu::TextureView& view(Texture texture) noexcept;
void begin_access(uint32_t textures);
void end_access(uint32_t textures);

// Rebuilds the scene into Texture::Upscaled. SceneColor, Depth and Motion must have been submitted.
struct SceneInfo {
  // How far the picture was shifted this time, in pixels of the render size.
  float jitterX = 0.f;
  float jitterY = 0.f;
  // Forget the previous pictures: this one has nothing to do with them.
  bool reset = false;
};
bool upscale(const SceneInfo& info);

// Matrices in rows, for vectors multiplied from the left.
struct CameraInfo {
  std::array<float, 16> viewToClip{};
  std::array<float, 16> clipToView{};
  std::array<float, 16> clipToPreviousClip{};
  std::array<float, 16> previousClipToClip{};
  float nearPlane = 1.f;
  float farPlane = 100000.f;
  // Vertical, in radians.
  float fieldOfView = 1.f;
  float aspectRatio = 1.f;
  // Brings distances to the scale Frame Generation's thresholds are made for, where the near plane is 10 cm away.
  float depthScale = 1.f;
};
// A camera's view: the whole picture, or a player's part of it in split screen.
struct View {
  CameraInfo camera;
  // Where it is in the picture, and in the depth and motion textures.
  Rect picture;
  Rect guides;
  // Nothing in the previous picture belongs to it.
  bool reset = false;
};
constexpr size_t MaxViews = 4;
// Writes generated picture `index` (from 1) of `count` into Texture::Generated, evenly spaced between the previous
// rendered picture and this one. `count` is up to `active().generatedFrames` and may be another one for every rendered
// picture; the pictures of one must be asked for in order and without gaps. What no view covers is taken from the
// current picture. `frame` counts the rendered pictures.
bool generate(uint32_t index, uint32_t count, std::span<const View> views, bool reset, uint64_t frame);
// Whether the graphics card has finished the last of them.
bool generated_all() noexcept;

// Releases everything before the device goes. Nothing can be configured afterwards.
void shutdown() noexcept;
// Whether NVIDIA's driver library was loaded. Its exit code must not run once other threads have been ended: end the
// process with TerminateProcess then.
bool in_process() noexcept;
} // namespace aurora::webgpu::dlss
