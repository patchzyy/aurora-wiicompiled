#include <gtest/gtest.h>

#include "gfx/frame.hpp"
#include "gfx/frame_packet.hpp"
#include "gfx/lru_cache.hpp"
#include "gfx/readback/readback.hpp"
#include "gfx/recording.hpp"
#include "gfx/resources.hpp"
#include "gfx/temporal.hpp"
#include "gfx/texture.hpp"
#include "webgpu/gpu.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace aurora::gfx {
namespace {

constexpr auto ColorFormat = wgpu::TextureFormat::RGBA8Unorm;
constexpr auto DepthFormat = wgpu::TextureFormat::Depth24Plus;

class GfxRecordingTest : public ::testing::Test {
protected:
  void SetUp() override {
    detail::resources().limits.minUniformBufferOffsetAlignment = 256;
    detail::resources().limits.minStorageBufferOffsetAlignment = 256;
    webgpu::g_graphicsConfig.surfaceConfiguration.format = ColorFormat;
    webgpu::g_graphicsConfig.depthFormat = DepthFormat;
    webgpu::g_graphicsConfig.msaaSamples = 1;
    webgpu::g_frameBuffer.size = {640, 480, 1};
    webgpu::g_frameBuffer.format = ColorFormat;
    webgpu::g_depthBuffer.size = {640, 480, 1};
    webgpu::g_depthBuffer.format = DepthFormat;
    detail::testing::suppress_render_worker(true);
    begin_frame();
  }

  void TearDown() override {
    if (recordingActive) {
      if (is_offscreen()) {
        end_offscreen();
      }
      finish();
      detail::end_recording();
    }
    detail::shutdown_recording();
  }

  void seed(uint32_t width, uint32_t height) {
    detail::testing::seed_offscreen_cache(width, height, ColorFormat, DepthFormat);
  }

  bool cached(uint32_t width, uint32_t height) {
    return detail::testing::is_offscreen_cached(width, height, ColorFormat, DepthFormat);
  }

  void next_frame() {
    finish();
    detail::end_recording();
    frame = {};
    begin_frame();
  }

  void begin_frame() {
    // Every finished frame writes uniforms.
    frame.uniforms.chunks = {staging_chunk(uniformMemory)};
    detail::begin_recording(frame, 0);
  }

  // A staging chunk in plain memory, as there is no device to map one from.
  static detail::StagingBuffer staging_chunk(std::vector<uint8_t>& memory) {
    memory.resize(detail::StagingChunkSize);
    return {.data = memory.data(), .size = memory.size()};
  }

  void copy_current_offscreen() {
    const auto& pass = frame.renderPasses.back();
    const auto& size = pass.colorAttachments[SceneColorAttachmentIndex].size;
    auto target = std::make_shared<TextureRef>(wgpu::Texture{}, wgpu::TextureView{}, wgpu::TextureView{}, size,
                                               ColorFormat, 1, GX_TF_RGBA8);
    resolve_pass_into(std::move(target), {0, 0, static_cast<int32_t>(size.width), static_cast<int32_t>(size.height)},
                      false, false, false, {}, 1.f, GX_TF_RGBA8, GX_PF_RGBA6_Z24);
  }

  size_t count_efb_passes() const {
    return static_cast<size_t>(
        std::ranges::count_if(frame.renderPasses, [](const auto& pass) { return pass.label.starts_with("EFB"); }));
  }

  std::vector<uint8_t> uniformMemory;
  detail::FramePacket frame;
  bool recordingActive = true;
};

TEST(GfxStorage, WrapReservesAFullFrame) {
  constexpr uint32_t lastBase = DeviceStorageSize - StorageBufferSize;
  EXPECT_EQ(detail::next_storage_base(0, 257, 256), 512u);
  EXPECT_EQ(detail::next_storage_base(lastBase - 256, 1, 256), lastBase);
  EXPECT_EQ(detail::next_storage_base(lastBase, 0, 256), lastBase);
  EXPECT_EQ(detail::next_storage_base(lastBase, 1, 256), 0u);
}

TEST_F(GfxRecordingTest, StorageOffsetsAreAbsoluteAndCopySizesStayLocal) {
  std::vector<uint8_t> memory;
  frame.storage.chunks = {staging_chunk(memory)};
  frame.storageBase = 4096;
  const uint32_t value = 42;
  EXPECT_EQ(push_storage(value).offset, 4096u);
  EXPECT_EQ(push_storage(value).offset, 4352u);
  // Memory to write into later: at its place in the staging memory, with the place on the device.
  const auto [mapped, range] = map_storage(sizeof(value));
  EXPECT_EQ(range.offset, 4608u);
  EXPECT_EQ(mapped.data(), memory.data() + 512);
  finish();
  ASSERT_FALSE(frame.ops.empty());
  EXPECT_EQ(frame.storage.size, 516u);
  detail::end_recording();
  recordingActive = false;
  EXPECT_EQ(frame.stats.lastStorageSize, 516u);
}

TEST_F(GfxRecordingTest, PushSplitsAcrossChunksWithoutPadding) {
  std::array<std::vector<uint8_t>, 2> memory;
  frame.verts.chunks = {staging_chunk(memory[0]), staging_chunk(memory[1])};
  frame.verts.size = detail::StagingChunkSize - 3;
  const std::array<uint8_t, 8> data{1, 2, 3, 4, 5, 6, 7, 8};
  // Merged draws append unaligned and need the exact next offset.
  EXPECT_EQ(push_verts(data.data(), data.size(), 0).offset, detail::StagingChunkSize - 3);
  EXPECT_EQ(frame.verts.size, detail::StagingChunkSize + 5);
  EXPECT_TRUE(std::equal(data.begin(), data.begin() + 3, memory[0].end() - 3));
  EXPECT_TRUE(std::equal(data.begin() + 3, data.end(), memory[1].begin()));
}

TEST_F(GfxRecordingTest, MoreCanBeStagedAfterTheRecording) {
  std::array<std::vector<uint8_t>, 2> memory;
  frame.verts.chunks = {staging_chunk(memory[0]), staging_chunk(memory[1])};
  frame.verts.size = detail::StagingChunkSize - 6;
  detail::StagedRegion region{frame.verts};
  const auto begin = region.reserve(8, 4, 0);
  ASSERT_EQ(begin, detail::StagingChunkSize - 4);
  EXPECT_EQ(frame.verts.size, detail::StagingChunkSize + 4);
  const std::array<uint8_t, 8> data{1, 2, 3, 4, 5, 6, 7, 8};
  region.write(*begin, data.data(), data.size());
  EXPECT_TRUE(std::equal(data.begin(), data.begin() + 4, memory[0].end() - 4));
  EXPECT_TRUE(std::equal(data.begin() + 4, data.end(), memory[1].begin()));

  // Up to the last byte that has to stay free, and not one more.
  frame.verts.chunks.assign(VertexBufferSize / detail::StagingChunkSize, staging_chunk(memory[0]));
  frame.verts.size = VertexBufferSize - 64;
  EXPECT_FALSE(region.reserve(32, 4, 33));
  EXPECT_EQ(frame.verts.size, VertexBufferSize - 64);
  EXPECT_EQ(region.reserve(32, 4, 32), VertexBufferSize - 64);
}

TEST_F(GfxRecordingTest, MappedUniformsNeverStraddleChunks) {
  std::vector<uint8_t> memory;
  frame.uniforms.chunks.push_back(staging_chunk(memory));
  frame.uniforms.size = detail::StagingChunkSize - 256;
  const auto [mapped, range] = map_uniform(512);
  EXPECT_EQ(range.offset, detail::StagingChunkSize);
  EXPECT_EQ(mapped.data(), memory.data());
  frame.uniforms.size = 0;
}

TEST_F(GfxRecordingTest, CreateRestoreReturnsToEfb) {
  seed(320, 180);
  begin_offscreen(320, 180);
  ASSERT_TRUE(is_offscreen());

  end_offscreen();

  EXPECT_FALSE(is_offscreen());
  ASSERT_EQ(frame.renderPasses.size(), 2u);
  EXPECT_TRUE(frame.renderPasses[0].sealed);
  EXPECT_TRUE(frame.renderPasses[0].discardable);
  EXPECT_EQ(count_efb_passes(), 1u);
}

TEST_F(GfxRecordingTest, EfbPassUsesDiscoveredSceneLayout) {
  ASSERT_FALSE(frame.renderPasses.empty());
  const auto discovered = scene_render_target_layout();
  const auto targetLayout = frame.renderPasses.front().target_layout();

  EXPECT_EQ(targetLayout.key, discovered.key);
  EXPECT_EQ(targetLayout.colorAttachmentCount, discovered.colorAttachmentCount);
  EXPECT_EQ(targetLayout.colorAttachments[SceneColorAttachmentIndex].semantic, ColorAttachmentSemantic::SceneColor);
}

TEST_F(GfxRecordingTest, CopiedOffscreenPassIsRetainedOnRestore) {
  seed(320, 180);
  begin_offscreen(320, 180);
  copy_current_offscreen();

  end_offscreen();

  ASSERT_EQ(frame.renderPasses.size(), 3u);
  EXPECT_TRUE(frame.renderPasses[0].sealed);
  EXPECT_FALSE(frame.renderPasses[0].discardable);
  EXPECT_TRUE(frame.renderPasses[0].has_consumer());
  EXPECT_TRUE(frame.renderPasses[1].sealed);
  EXPECT_TRUE(frame.renderPasses[1].discardable);
}

TEST_F(GfxRecordingTest, ReplacementRetainsCopiedPassesAndDiscardsContinuations) {
  seed(320, 180);
  seed(160, 90);
  begin_offscreen(320, 180);
  copy_current_offscreen();
  begin_offscreen(160, 90);
  copy_current_offscreen();

  end_offscreen();

  ASSERT_EQ(frame.renderPasses.size(), 5u);
  EXPECT_TRUE(frame.renderPasses[0].has_consumer());
  EXPECT_FALSE(frame.renderPasses[0].discardable);
  EXPECT_TRUE(frame.renderPasses[1].discardable);
  EXPECT_TRUE(frame.renderPasses[2].has_consumer());
  EXPECT_FALSE(frame.renderPasses[2].discardable);
  EXPECT_TRUE(frame.renderPasses[3].discardable);
  EXPECT_EQ(count_efb_passes(), 1u);
}

TEST_F(GfxRecordingTest, RepeatedUncopiedCreatesDiscardEarlierPasses) {
  seed(320, 180);
  seed(160, 90);
  begin_offscreen(320, 180);
  begin_offscreen(160, 90);
  end_offscreen();

  ASSERT_EQ(frame.renderPasses.size(), 3u);
  EXPECT_TRUE(frame.renderPasses[0].sealed);
  EXPECT_TRUE(frame.renderPasses[0].discardable);
  EXPECT_TRUE(frame.renderPasses[1].sealed);
  EXPECT_TRUE(frame.renderPasses[1].discardable);
  EXPECT_EQ(count_efb_passes(), 1u);
}

TEST_F(GfxRecordingTest, PublicCreatePassRejectsExistingOffscreenPass) {
  seed(320, 180);
  seed(160, 90);
  ASSERT_TRUE(create_pass(320, 180));

  EXPECT_FALSE(create_pass(160, 90));

  ResolvedTargets ignored;
  EXPECT_TRUE(resolve_pass({.color = false, .depth = false}, ignored));
}

TEST_F(GfxRecordingTest, FinalizedPassesAreSealedOrDeliberatelyDiscarded) {
  seed(320, 180);
  seed(160, 90);
  begin_offscreen(320, 180);
  copy_current_offscreen();
  begin_offscreen(160, 90);
  end_offscreen();
  finish();

  ASSERT_FALSE(frame.renderPasses.empty());
  for (const auto& pass : frame.renderPasses) {
    EXPECT_TRUE(pass.sealed);
    if (!pass.has_consumer() && pass.label.starts_with("Offscreen")) {
      EXPECT_TRUE(pass.discardable);
    }
  }
  detail::end_recording();
  recordingActive = false;
}

std::shared_ptr<readback::Job> make_readback_job(readback::StreamHandle stream) {
  return readback::create_job(stream, readback::next_sequence(stream), readback::JobKind::Efb,
                              {{.key = 0, .payloadSize = 4}}, 4);
}

std::vector<detail::FrameOpType> op_types(const detail::FramePacket& frame) {
  std::vector<detail::FrameOpType> types;
  for (const auto& op : frame.ops) {
    types.push_back(op.type);
  }
  return types;
}

TEST_F(GfxRecordingTest, EfbReadbackSealsPassWithContentOnly) {
  using enum detail::FrameOpType;
  const auto stream = readback::create_stream();
  ASSERT_TRUE(push_readback_op(make_readback_job(stream), true));
  EXPECT_EQ(op_types(frame), (std::vector{RenderPass, Readback}));
  ASSERT_EQ(frame.renderPasses.size(), 2u);
  EXPECT_FALSE(frame.renderPasses[1].sealed);
  ASSERT_TRUE(push_readback_op(make_readback_job(stream), true));
  EXPECT_EQ(op_types(frame), (std::vector{RenderPass, Readback, Readback}));
  EXPECT_EQ(frame.renderPasses.size(), 2u);
  finish();
  EXPECT_EQ(op_types(frame), (std::vector{RenderPass, Readback, Readback, RenderPass}));
  detail::end_recording();
  recordingActive = false;
  readback::destroy_stream(stream);
}

TEST_F(GfxRecordingTest, CopyReadbackNeverBreaksPasses) {
  using enum detail::FrameOpType;
  const auto stream = readback::create_stream();
  ASSERT_TRUE(push_readback_op(make_readback_job(stream), false));
  EXPECT_EQ(op_types(frame), (std::vector{Readback}));
  EXPECT_EQ(frame.renderPasses.size(), 1u);
  readback::destroy_stream(stream);
}

TEST_F(GfxRecordingTest, EfbReadbackRejectsOffscreenPasses) {
  seed(320, 180);
  begin_offscreen(320, 180);
  const auto stream = readback::create_stream();
  EXPECT_FALSE(push_readback_op(make_readback_job(stream), true));
  EXPECT_TRUE(readback_capture().offscreen);
  readback::destroy_stream(stream);
}

TEST_F(GfxRecordingTest, OffscreenBudgetIncludesColorAndDepth) {
  seed(2048, 2048); // 16 MiB color + 16 MiB depth
  seed(4096, 1024); // Another 32 MiB
  ASSERT_EQ(detail::testing::offscreen_cache_stats().bytes, RenderTextureCacheLimits.bytes);
  ASSERT_EQ(detail::testing::offscreen_cache_stats().entries, 2);

  begin_offscreen(2048, 2048); // Refresh the older entry within the same frame.
  end_offscreen();
  seed(1024, 4096);

  EXPECT_TRUE(cached(2048, 2048));
  EXPECT_FALSE(cached(4096, 1024));
  EXPECT_TRUE(cached(1024, 4096));
  EXPECT_EQ(detail::testing::offscreen_cache_stats().bytes, RenderTextureCacheLimits.bytes);
}

TEST_F(GfxRecordingTest, OffscreenBudgetBoundsContinuousSizeChanges) {
  for (uint32_t width = 256; width < 2048; ++width) {
    seed(width, 1024);
    begin_offscreen(width, 1024);
    end_offscreen();
    EXPECT_LE(detail::testing::offscreen_cache_stats().bytes, RenderTextureCacheLimits.bytes);
  }
  EXPECT_FALSE(cached(256, 1024));
  EXPECT_TRUE(cached(2047, 1024));
}

TEST_F(GfxRecordingTest, OversizedOffscreenDoesNotDisplaceReusableSizes) {
  seed(320, 240);
  seed(4096, 4096); // 128 MiB including depth
  EXPECT_TRUE(cached(320, 240));
  EXPECT_FALSE(cached(4096, 4096));
  EXPECT_EQ(detail::testing::offscreen_cache_stats().entries, 1);
}

TEST_F(GfxRecordingTest, OffscreenSweepKeepsHotSizesAndExpiresIdleOnes) {
  seed(320, 240);
  seed(160, 120);
  for (uint64_t i = 0; i < RenderTextureCacheLimits.idleFrames.value(); ++i) {
    begin_offscreen(320, 240);
    end_offscreen();
    next_frame();
  }
  EXPECT_TRUE(cached(160, 120)); // Exactly 32 frames old is still retained.
  for (uint64_t i = 0; i < RenderTextureCacheLimits.sweepFrames; ++i) {
    begin_offscreen(320, 240);
    end_offscreen();
    next_frame();
  }
  EXPECT_TRUE(cached(320, 240));
  EXPECT_FALSE(cached(160, 120));
  EXPECT_EQ(detail::testing::offscreen_cache_stats().entries, 1);
}

TEST_F(GfxRecordingTest, OffscreenReuseSurvivesEfbResizeCycles) {
  seed(320, 240);
  seed(640, 360);
  for (uint64_t i = 0; i < 4 * RenderTextureCacheLimits.idleFrames.value(); ++i) {
    const uint32_t width = i % 2 == 0 ? 640 : 1280;
    const uint32_t height = i % 2 == 0 ? 480 : 720;
    webgpu::g_frameBuffer.size = {width, height, 1};
    webgpu::g_depthBuffer.size = {width, height, 1};
    next_frame();
    ASSERT_TRUE(cached(width / 2, height / 2));
    begin_offscreen(width / 2, height / 2);
    const auto size = get_render_target_size();
    EXPECT_EQ(size.x, width / 2);
    EXPECT_EQ(size.y, height / 2);
    end_offscreen();
  }
  EXPECT_EQ(detail::testing::offscreen_cache_stats().entries, 2);
}

TEST_F(GfxRecordingTest, OffscreenKeyIncludesColorAndDepthFormats) {
  constexpr auto OtherColor = wgpu::TextureFormat::BGRA8Unorm;
  constexpr auto OtherDepth = wgpu::TextureFormat::Depth32Float;
  seed(320, 240);
  detail::testing::seed_offscreen_cache(320, 240, OtherColor, DepthFormat);
  detail::testing::seed_offscreen_cache(320, 240, OtherColor, OtherDepth);
  ASSERT_EQ(detail::testing::offscreen_cache_stats().entries, 3);
  EXPECT_EQ(detail::testing::offscreen_cache_stats().bytes, 3 * 320 * 240 * 8);

  for (const auto [color, depth] :
       {std::pair{ColorFormat, DepthFormat}, std::pair{OtherColor, DepthFormat}, std::pair{OtherColor, OtherDepth}}) {
    webgpu::g_graphicsConfig.surfaceConfiguration.format = color;
    webgpu::g_graphicsConfig.depthFormat = depth;
    begin_offscreen(320, 240);
    const auto layout = get_render_target_layout();
    EXPECT_EQ(layout.colorAttachments[SceneColorAttachmentIndex].format, color);
    EXPECT_EQ(layout.depthStencilFormat, depth);
    end_offscreen();
  }
}

// A frame with a 3D scene while DLSS runs, after another one.
class LayeredRecordingTest : public GfxRecordingTest {
protected:
  static constexpr ClipRect Everything{0, 0, 608, 456};
  static constexpr ClipRect UpperHalf{0, 0, 608, 228};

  void SetUp() override {
    webgpu::g_sceneBuffers.color = {.size = {427, 320, 1}, .format = ColorFormat};
    webgpu::g_sceneBuffers.depth = {.size = {427, 320, 1}, .format = DepthFormat};
    webgpu::g_sceneBuffers.motion = {.size = {427, 320, 1}, .format = webgpu::MotionBufferFormat};
    temporal::detail::g_state = {
        .active = true,
        .upscaling = true,
        .scene = {.target = {427, 320}, .visible = {405, 276}, .scale = {0.667f, 0.606f}},
        .output = {.target = {640, 480}, .visible = {608, 414}, .scale = {1.f, 0.909f}},
    };
    GfxRecordingTest::SetUp();
    select_draw_layer(DrawLayer::Scene, true, Everything);
    next_frame();
  }

  void TearDown() override {
    GfxRecordingTest::TearDown();
    temporal::detail::g_state = {};
    webgpu::g_sceneBuffers = {};
  }

  [[nodiscard]] size_t count(detail::FrameOpType type) const {
    return static_cast<size_t>(std::ranges::count(frame.ops, type, &detail::FrameOp::type));
  }
  [[nodiscard]] const detail::RenderPass& current() const { return frame.renderPasses.back(); }
  [[nodiscard]] bool draws_scene() const { return current().layer == temporal::EfbLayer::Scene; }
};

TEST_F(LayeredRecordingTest, FramesWithoutASceneAreDrawnInOrder) {
  // The scene of the frame before this one is over: no 3D in this one, so none is expected in the next.
  next_frame();
  EXPECT_FALSE(draws_scene());
  EXPECT_EQ(current().colorAttachmentCount, 1u);
  select_draw_layer(DrawLayer::Overlay, false, Everything);
  EXPECT_FALSE(draws_scene());
  EXPECT_EQ(count(detail::FrameOpType::JoinLayers), 0u);
}

TEST_F(LayeredRecordingTest, SceneHasItsOwnSizeAndAMotionTarget) {
  EXPECT_TRUE(draws_scene());
  ASSERT_EQ(current().colorAttachmentCount, 2u);
  EXPECT_EQ(current().colorAttachments[1].semantic, ColorAttachmentSemantic::Motion);
  EXPECT_EQ(get_render_target_size(), (Vec2<uint32_t>{427, 320}));
  EXPECT_EQ(get_efb_scale({640, 528}), (Vec2<float>{0.667f, 0.606f}));
}

TEST_F(LayeredRecordingTest, LayersTakeTurnsAndTheSceneComesFirst) {
  // Two players: each scene is followed by its own name tags.
  select_draw_layer(DrawLayer::Scene, true, UpperHalf);
  select_draw_layer(DrawLayer::Overlay, false, UpperHalf);
  EXPECT_FALSE(draws_scene());
  EXPECT_EQ(get_efb_scale({640, 528}), (Vec2<float>{1.f, 0.909f}));
  select_draw_layer(DrawLayer::Scene, true, {0, 228, 608, 228});
  EXPECT_TRUE(draws_scene());
  select_draw_layer(DrawLayer::Overlay, false, {0, 228, 608, 228});
  EXPECT_TRUE(frame.ops.empty());

  join_layers();
  EXPECT_FALSE(draws_scene());
  ASSERT_EQ(frame.ops.size(), 2u);
  EXPECT_EQ(frame.ops[0].type, detail::FrameOpType::RenderPass);
  EXPECT_EQ(frame.ops[0].renderPass->layer, temporal::EfbLayer::Scene);
  EXPECT_EQ(frame.ops[1].type, detail::FrameOpType::JoinLayers);
  EXPECT_TRUE(frame.temporalFrame.layered);
  EXPECT_TRUE(frame.temporalFrame.scene);
  EXPECT_FALSE(frame.temporalFrame.sceneAfterJoin);
  // Only once.
  join_layers();
  EXPECT_EQ(frame.ops.size(), 2u);
}

TEST_F(LayeredRecordingTest, CopiesBesideTheOverlayStayInTheScene) {
  select_draw_layer(DrawLayer::Overlay, false, UpperHalf);
  select_copy_layer({0, 456, 32, 32});
  EXPECT_TRUE(draws_scene());
  EXPECT_EQ(count(detail::FrameOpType::JoinLayers), 0u);
}

TEST_F(LayeredRecordingTest, CopiesOfTheOverlayJoinTheLayers) {
  select_draw_layer(DrawLayer::Overlay, false, UpperHalf);
  select_draw_layer(DrawLayer::Scene, true, {0, 228, 608, 228});
  select_copy_layer(Everything);
  EXPECT_FALSE(draws_scene());
  EXPECT_EQ(count(detail::FrameOpType::JoinLayers), 1u);
}

TEST_F(LayeredRecordingTest, UnknownDrawsEndTheSplit) {
  select_draw_layer(DrawLayer::Unknown, true, Everything);
  EXPECT_FALSE(draws_scene());
  EXPECT_FALSE(frame.temporalFrame.scene);
  select_draw_layer(DrawLayer::Scene, true, Everything);
  EXPECT_FALSE(draws_scene());
  EXPECT_TRUE(frame.temporalFrame.sceneAfterJoin);
}

TEST_F(LayeredRecordingTest, EveryFrameEndsJoined) {
  select_draw_layer(DrawLayer::Scene, true, Everything);
  finish();
  EXPECT_EQ(count(detail::FrameOpType::JoinLayers), 1u);
  EXPECT_EQ(frame.ops.back().type, detail::FrameOpType::RenderPass);
  EXPECT_EQ(frame.ops.back().renderPass->layer, temporal::EfbLayer::Output);
}
} // namespace
} // namespace aurora::gfx
