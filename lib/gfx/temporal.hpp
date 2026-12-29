#pragma once

// Frames for DLSS Super Resolution and DLSS Frame Generation.
//
// While one of them runs, a frame with a 3D scene is drawn in two layers. The scene goes into a framebuffer of its own,
// at the size DLSS wants it, shifted by a fraction of a pixel and with a motion vector for every pixel. What the game
// draws over it (name tags, HUD, menus) collects in a second pass at the full size, even while more of the scene
// follows, as in split screen. The layers are joined when the game asks for the finished picture: the scene is rebuilt
// at the full size and the second pass goes on top.

#include "types.hpp"
#include "../webgpu/dlss.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace aurora::gfx::detail {
struct FramePacket;
}
namespace aurora::gfx::tex_copy_conv {
struct ConvRequest;
}

namespace aurora::gfx::temporal {
// The framebuffer a pass draws into.
enum class EfbLayer : uint8_t {
  Output,
  Scene,
};

struct Layer {
  // Size of the framebuffer's textures, and of the part the display copy shows.
  Vec2<uint32_t> target;
  Vec2<uint32_t> visible;
  // Texture pixels per EFB pixel.
  Vec2<float> scale;
};

struct PlanInput {
  webgpu::dlss::Mode mode = webgpu::dlss::Mode::Off;
  uint32_t generatedFrames = 0;
  // Size of the EFB and of the part the display copy shows, in the guest's pixels.
  Vec2<uint32_t> efb;
  Vec2<uint32_t> visibleEfb;
  // Render target size without DLSS.
  Vec2<uint32_t> framebuffer;
  // Size of the picture in the window.
  Vec2<uint32_t> picture;

  bool operator==(const PlanInput&) const = default;
};
struct Plan {
  Layer scene;
  Layer output;
  webgpu::dlss::Setup setup;
  // Added to the scene's texture level of detail, which would otherwise suit the smaller size.
  float mipBias = 0.f;
  uint32_t jitterPhases = 1;
};
Plan make_plan(const PlanInput& input) noexcept;
// Offset number `index` of a sequence that covers a pixel evenly: more than -0.5 and less than 0.5 on both axes.
Vec2<float> jitter_offset(uint32_t index, uint32_t phases) noexcept;
// An edge belongs to the pixel whose middle comes after it. A little more than the half, so that an edge right in the
// middle goes the same way whoever computes it, the shaders too.
constexpr float PixelMiddle = 0.5f + 1.f / 512.f;
// The hardware leaves out the last row or column of a view that ends inside it, which DLSS would drag into the picture.
// So the scene's views get their edges on whole pixels, where a copy's rectangle has them too
// (gx::map_logical_scissor), and with Frame Generation the 2D layers over them do as well; others only those that miss
// them by a rounding error.
Viewport on_whole_pixels(const Viewport& view, EfbLayer layer) noexcept;

// A camera the scene was drawn through.
struct SceneView {
  // In the guest's pixels.
  Viewport area;
  webgpu::dlss::CameraInfo camera;
  bool reset = false;
  uint64_t vertices = 0;
};
// The views Frame Generation can follow in a picture that shows `visible` of the guest's pixels: one, or several side
// by side. None if they lie over each other.
std::vector<webgpu::dlss::View> views_to_follow(std::span<const SceneView> views, Vec2<float> visible,
                                                webgpu::dlss::Size picture, webgpu::dlss::Size guides);

// How many pictures to generate for a frame: as many as wanted, or fewer while the graphics card cannot keep up.
// Without this the game would have to wait for it, and slow down.
class GenerationBudget {
public:
  explicit GenerationBudget(uint32_t wanted = 0) noexcept : m_wanted{wanted}, m_count{wanted} {}
  [[nodiscard]] uint32_t count() const noexcept { return m_count; }
  // For each frame after one that got pictures: whether the graphics card had finished those.
  void note(bool keptUp) noexcept;

private:
  static constexpr uint32_t FirstPatience = 300;
  uint32_t m_wanted;
  uint32_t m_count;
  uint32_t m_late = 0;
  // Frames in a row that kept up, and as many as it takes until another picture is tried: more each time that was in
  // vain.
  uint32_t m_inTime = 0;
  uint32_t m_patience = FirstPatience;
  bool m_trying = false;
};

struct State {
  // Frames have a motion target, and those with a scene are drawn in layers.
  bool active = false;
  bool upscaling = false;
  uint32_t generatedFrames = 0;
  Layer scene;
  Layer output;
  float mipBias = 0.f;
  uint32_t jitterPhases = 1;
};
namespace detail {
// Changes only while the render worker is idle.
extern State g_state;
// Above every viewport depth until the runtime has described its frames.
extern float g_sceneDepthStart;
extern float g_unitsPerMeter;
} // namespace detail
inline const State& state() noexcept { return detail::g_state; }
inline bool active() noexcept { return detail::g_state.active; }
// Viewport depth at which the scene starts. Draws in front of it are 2D layers over the scene.
inline float scene_depth_start() noexcept { return detail::g_sceneDepthStart; }
inline float units_per_meter() noexcept { return detail::g_unitsPerMeter; }

// Frame producer, between two frames: puts changed settings and sizes into effect.
void apply_settings();
void shutdown() noexcept;

// What a frame carries for DLSS.
struct Frame {
  // Recorded in layers, with a join operation.
  bool layered = false;
  // The scene layer holds 3D.
  bool scene = false;
  // The layers were joined early and more of the scene followed.
  bool sceneAfterJoin = false;
  // Written when the frame is complete: the previous picture is of no use, and how the cameras moved since.
  bool reset = true;
  std::vector<SceneView> views;
  // The display copy as it was before the 2D layers; only with Frame Generation.
  TextureHandle pictureWithoutOverlay;

  // Render worker only: commands to submit before the frame's encoder, each followed by an evaluation.
  struct Part {
    wgpu::CommandBuffer commands;
    webgpu::dlss::SceneInfo info;
  };
  std::vector<Part> parts;
};

// The rest runs on the render worker.
void begin_encoding();
// Encodes the join. `replayWeight` is the moment a repetition of the frame shows, from 0 for the previous frame to 1
// for this one; negative for the frame itself, while it is still being recorded.
void encode_join(wgpu::CommandEncoder& cmd, gfx::detail::FramePacket& frame, float replayWeight);
// Frame Generation: repeats the copy of the finished picture as it was before the 2D layers, and notes how much these
// cover of each pixel. DLSS sees the scene only; blended into its pictures, moving text would break up.
void encode_copy_without_overlay(const wgpu::CommandEncoder& cmd, const tex_copy_conv::ConvRequest& request,
                                 const TextureHandle& destination);
// `weight` is the moment the repetition shows.
void begin_replay(float weight);
// Submits a repetition encoded so far; `cmd` continues after it.
void finish_replay(wgpu::CommandEncoder& cmd, const gfx::detail::FramePacket& frame);
// Submits the scene and rebuilds it. finish_frame does it for a frame that has not been here.
void submit_scene(gfx::detail::FramePacket& frame);
// How many pictures a frame gets at the moment, if it is in time.
uint32_t generation_count() noexcept;
enum class Generation : uint8_t {
  None,
  // Wanted, but none could be shown in time any more.
  TooLate,
  Wanted,
};
// Submits everything of the frame up to its finished picture. If wanted, prepares pictures between the previous one and
// this one and returns how many are worth showing; each is made by generate_picture, in order.
uint32_t finish_frame(gfx::detail::FramePacket& frame, wgpu::CommandEncoder& cmd,
                      const webgpu::TextureWithSampler& picture, Generation generation);
// Makes generated picture `index` (from 0).
bool generate_picture(const gfx::detail::FramePacket& frame, uint32_t index);
// Puts the current picture's 2D layers over it. `cmd` has to be submitted before end_generated_picture.
const webgpu::TextureWithSampler& encode_generated_picture(const wgpu::CommandEncoder& cmd);
void end_generated_picture();
} // namespace aurora::gfx::temporal
