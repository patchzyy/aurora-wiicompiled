#include <gtest/gtest.h>

#include "gfx/frame.hpp"
#include "gfx/frame_packet.hpp"
#include "gfx/lru_cache.hpp"
#include "gfx/readback/readback.hpp"
#include "gfx/recording.hpp"
#include "gfx/resources.hpp"
#include "gfx/texture.hpp"
#include "gx/fifo.hpp"
#include "gx/frame_interpolation.hpp"
#include "gx/gx.hpp"
#include "gx/pipeline.hpp"
#include "gx/regs.hpp"
#include "gx/texture.hpp"
#include "webgpu/gpu.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <utility>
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

class ReplayInputsTest : public GfxRecordingTest {
protected:
  void SetUp() override {
    GfxRecordingTest::SetUp();
    previous = gx::detail::g_frameInterpolationRecording.exchange(true);
  }

  void TearDown() override {
    gx::detail::g_frameInterpolationRecording = previous;
    GfxRecordingTest::TearDown();
  }

  static TextureHandle target() {
    return std::make_shared<TextureRef>(wgpu::Texture{}, wgpu::TextureView{}, wgpu::TextureView{},
                                        wgpu::Extent3D{32, 32, 1}, ColorFormat, 1, GX_TF_RGBA8);
  }

  static void resolve(const TextureHandle& dst, bool display = false) {
    resolve_pass_into(dst, {0, 0, 32, 32}, false, false, false, {}, 1.f, GX_TF_RGBA8, GX_PF_RGBA6_Z24,
                      {.captureDepthSnapshot = display});
  }

  bool previous = false;
};

TEST_F(ReplayInputsTest, OnlyReadsBeforeTheFirstWriteNeedSaving) {
  const auto dst = target();
  resolve(dst);
  note_texture_read(dst);
  resolve(dst);
  EXPECT_TRUE(frame.replayInputs.empty());
  EXPECT_FALSE(frame.needsNativePose);
  next_frame();
  ++frame.frameId;
  note_texture_read(dst);
  resolve(dst);
  EXPECT_TRUE(frame.needsNativePose);
  note_texture_read(dst);
  resolve(dst);
  EXPECT_EQ(frame.replayInputs.size(), 1u);
}

TEST_F(ReplayInputsTest, OnlyTheFirstPartialWriteNeedsThePreviousPixels) {
  const auto src = target(), dst = target();
  queue_texture_blit(src, dst, {4, 4, 8, 8});
  queue_texture_blit(src, dst, {8, 8, 8, 8});
  EXPECT_EQ(frame.replayInputs.size(), 1u);
  EXPECT_TRUE(frame.needsNativePose);
  resolve(src);
  EXPECT_EQ(frame.replayInputs.size(), 1u);
  note_texture_read(src);
  EXPECT_EQ(frame.replayInputs.size(), 2u);
  const auto initialized = target();
  queue_texture_blit(src, initialized);
  queue_texture_blit(src, initialized, {4, 4, 8, 8});
  EXPECT_EQ(frame.replayInputs.size(), 2u);
}

TEST_F(ReplayInputsTest, PaletteConversionsAndReadbacksConsumeCopies) {
  const auto src = target(), dst = target(), capture = target();
  queue_palette_conv({.src = src, .dst = dst});
  note_texture_read(dst);
  resolve(dst);
  EXPECT_TRUE(frame.replayInputs.empty());
  resolve(src);
  note_texture_read(src);
  EXPECT_EQ(frame.replayInputs.size(), 1u);
  auto job = std::make_shared<readback::Job>();
  job->copies.push_back({.texture = capture});
  ASSERT_TRUE(push_readback_op(std::move(job), false));
  resolve(capture);
  note_texture_read(capture);
  EXPECT_EQ(frame.replayInputs.size(), 2u);
}

TEST_F(ReplayInputsTest, OtherPicturesOnlyMakeTheCopiesThatAreRead) {
  const auto dst = target(), patched = target(), display = target();
  note_texture_read(dst);
  resolve(dst);
  resolve(dst);
  EXPECT_FALSE(frame.renderPasses[0].copyRead);
  EXPECT_FALSE(frame.renderPasses[1].copyRead);
  // nothing to put back while only the frame itself writes it, but it still has to show its own pose
  EXPECT_TRUE(frame.replayInputs.empty());
  EXPECT_TRUE(frame.needsNativePose);
  note_texture_read(dst);
  EXPECT_FALSE(frame.renderPasses[0].copyRead);
  EXPECT_TRUE(frame.renderPasses[1].copyRead);
  EXPECT_EQ(frame.replayInputs.size(), 1u);
  resolve(patched);
  EXPECT_FALSE(frame.renderPasses[2].copyRead);
  queue_texture_blit(dst, patched, {4, 4, 8, 8});
  EXPECT_TRUE(frame.renderPasses[2].copyRead);
  resolve(display, true);
  EXPECT_TRUE(frame.renderPasses[3].copyRead);
}

TEST_F(ReplayInputsTest, NothingShowsTheEfbAfterTheDisplayCopy) {
  resolve(target(), true);
  finish();
  EXPECT_FALSE(frame.renderPasses.front().unseen);
  EXPECT_TRUE(frame.renderPasses.back().unseen);
  next_frame();
  resolve(target());
  finish();
  EXPECT_FALSE(frame.renderPasses.back().unseen);
}

TEST_F(ReplayInputsTest, DisplayCopiesAndPlainFramesDoNotNeedBackups) {
  const auto display = target(), plain = target();
  note_texture_read(display);
  resolve(display, true);
  gx::detail::g_frameInterpolationRecording = false;
  note_texture_read(plain);
  resolve(plain);
  queue_texture_blit(display, target(), {4, 4, 8, 8});
  EXPECT_TRUE(frame.replayInputs.empty());
}

TEST_F(ReplayInputsTest, APictureOfSeveralCopiesIsNotPutBack) {
  const auto upper = target(), lower = target(), picture = target();
  picture->onlyShown = true;
  resolve(upper, true);
  resolve(lower, true);
  queue_texture_blit(upper, picture, {0, 0, 32, 16});
  queue_texture_blit(lower, picture, {0, 16, 32, 16});
  EXPECT_TRUE(frame.replayInputs.empty());
  EXPECT_FALSE(frame.needsNativePose);
}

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
  finish();
  ASSERT_FALSE(frame.ops.empty());
  EXPECT_EQ(frame.storage.size, 260u);
  detail::end_recording();
  recordingActive = false;
  EXPECT_EQ(frame.stats.lastStorageSize, 260u);
}

TEST_F(GfxRecordingTest, GrowingStorageDoesNotOverwriteOtherArraysOrSealedFrames) {
  std::array<std::vector<uint8_t>, 2> memory;
  frame.storage.chunks = {staging_chunk(memory[0]), staging_chunk(memory[1])};
  frame.storage.size = detail::StagingChunkSize - 256;
  frame.storageBase = 4096;
  std::array<uint8_t, 512> data{};
  data.fill(42);
  const auto region = push_storage_array(data.data(), 16, 512);
  const auto other = push_storage(data.data(), 4);
  ASSERT_EQ(other.offset, region.offset + 512);
  data.fill(13);
  EXPECT_FALSE(extend_storage_array({0, 512}, 16, data.data(), 300));
  EXPECT_FALSE(extend_storage_array(region, 16, data.data(), 513));
  ASSERT_TRUE(extend_storage_array(region, 16, data.data(), 300));
  EXPECT_EQ(memory[0][memory[0].size() - 256], 42);
  EXPECT_EQ(memory[0].back(), 13);
  EXPECT_EQ(memory[1][43], 13);
  EXPECT_EQ(memory[1][44], 0);
  EXPECT_EQ(memory[1][256], 42);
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

TEST_F(GfxRecordingTest, FinishWithFullUniformStaging) {
  frame.uniforms.size = frame.uniforms.capacity;
  EXPECT_FALSE(detail::StagedRegion{frame.uniforms}.reserve(256, 256, 0));
  finish();
  EXPECT_EQ(frame.uniforms.size, frame.uniforms.capacity);
  EXPECT_FALSE(frame.ops.empty());
}

TEST_F(GfxRecordingTest, LastInterpolationBlockLeavesSpaceForBaseDraws) {
  std::vector<uint8_t> memory;
  frame.uniforms.chunks.assign(UniformBufferSize / detail::StagingChunkSize, staging_chunk(memory));
  frame.uniforms.size = UniformBufferSize - BaseUniformBudget - 5 * 1024;
  detail::StagedRegion region{frame.uniforms};
  EXPECT_FALSE(region.reserve(5 * 1025, 256, BaseUniformBudget));
  EXPECT_TRUE(region.reserve(5 * 1024, 256, BaseUniformBudget));
  EXPECT_FALSE(region.reserve(256, 256, BaseUniformBudget));
  EXPECT_TRUE(draw_space_available(0, 0, 0, 0, 2 * gx::MaxUniformSize));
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

TEST_F(GfxRecordingTest, FullScreenTexturesStayCachedAtEveryResolution) {
  webgpu::g_frameBuffer.size = {7680, 4320, 1};
  next_frame();
  seed(7680, 4320);
  seed(7680, 4319);
  EXPECT_TRUE(cached(7680, 4320));
  EXPECT_TRUE(cached(7680, 4319));

  EXPECT_GE(gx::texture::copy_cache_budget(), uint64_t{4} * 7680 * 4320 * 4);

  webgpu::g_frameBuffer.size = {640, 480, 1};
  next_frame();
  EXPECT_FALSE(cached(7680, 4320));
  EXPECT_EQ(gx::texture::copy_cache_budget(), RenderTextureCacheLimits.bytes);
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

TEST(GfxRecording, DisjointLogicOpTilesStayBatched) {
  auto& state = gx::g_gxState;
  auto previous = std::exchange(state, gx::GXState{});
  state.vtxDesc[GX_VA_POS] = GX_DIRECT;
  state.vtxFmts[GX_VTXFMT0].attrs[GX_VA_POS] = {GX_POS_XY, GX_U8};
  state.pnMtx[0].pos = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
  state.proj = {{1.f / 32, 0, 0, -1}, {0, 1.f / 32, 0, -1}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  std::vector<u8> vertices;
  std::vector<u16> indices;
  for (u8 y = 0; y < 64; ++y) {
    for (u8 x = 0; x < 64; ++x) {
      const auto base = static_cast<u16>(vertices.size() / 2);
      const auto right = static_cast<u8>(x + 1), bottom = static_cast<u8>(y + 1);
      vertices.insert(vertices.end(), {x, y, right, y, right, bottom, x, bottom});
      for (int corner : {0, 1, 2, 2, 3, 0}) indices.push_back(static_cast<u16>(base + corner));
    }
  }
  const auto batch = [&] {
    return gx::fifo::logic_batch_size(GX_VTXFMT0, vertices, static_cast<u16>(vertices.size() / 2),
                                      {reinterpret_cast<const u8*>(indices.data()), indices.size() * sizeof(u16)});
  };
  EXPECT_EQ(batch(), 8192u);
  state.proj.m0[1] = 0.5f;
  EXPECT_EQ(batch(), 1u);
  state.proj.m0[1] = 0;
  // duplicate the first tile, then fold its second triangle onto the first
  std::copy_n(indices.begin(), 6, indices.begin() + 6);
  EXPECT_EQ(batch(), 2u);
  indices[4] = 1;
  EXPECT_EQ(batch(), 1u);
  state = std::move(previous);
}

TEST_F(GfxRecordingTest, LargeScissorsOnlyKeepPixelsInsideTheViewport) {
  for (const int32_t origin : {64, 63}) {
    set_viewport({0.f, 0.f, 64.f, 64.f, 0.f, 1.f});
    set_scissor({origin, origin, INT32_MAX, INT32_MAX});
    push_draw_command(gx::DrawData{});
    next_frame();
    EXPECT_EQ(frame.renderPasses.front().clearDepth, origin == 64);
  }
}

TEST_F(GfxRecordingTest, DrawDoneBetweenFramesKeepsStateAndCallbacks) {
  finish();
  detail::end_recording();
  auto previous = std::exchange(gx::g_gxState, gx::GXState{});
  gx::fifo::init();
  GXInit(nullptr, 0);
  gx::fifo::clear_buffer();

  static std::vector<u16> events;
  events.clear();
  const auto sync = GXSetDrawSyncCallback([](u16 token) { events.push_back(token); });
  const auto done = GXSetDrawDoneCallback([] { events.push_back(0); });
  GXSetViewport(0, 0, 320, 240, 0, 1);
  GXSetScissorBoxOffset(0, 0);
  GXSetScissor(0, 0, 320, 240);
  GXClearVtxDesc();
  GXSetVtxDesc(GX_VA_POS, GX_DIRECT);
  GXSetVtxAttrFmt(GX_VTXFMT0, GX_VA_POS, GX_POS_XY, GX_F32, 0);
  GXBegin(GX_POINTS, GX_VTXFMT0, 1);
  GXPosition2f32(1.f, 2.f);
  GXEnd();
  GXCopyDisp(nullptr, GX_FALSE);
  GXSetDrawSync(42);
  GXDrawDone();

  EXPECT_EQ(events, (std::vector<u16>{42, 0}));
  EXPECT_EQ(gx::g_gxState.logicalViewport.width, 320.f);
  EXPECT_EQ(gx::g_gxState.logicalScissor.height, 240);
  EXPECT_EQ(gx::fifo::get_buffer_size(), 0u);

  frame = {};
  begin_frame();
  gx::fifo::begin_frame();
  GXDrawDone();
  gx::fifo::end_frame();
  EXPECT_EQ(events, (std::vector<u16>{42, 0, 0}));
  EXPECT_EQ(frame.renderPasses.front().commands.front().data.setViewport.width, gx::mapped_render_viewport().width);
  GXSetDrawSyncCallback(sync);
  GXSetDrawDoneCallback(done);
  gx::fifo::shutdown();
  gx::g_gxState = std::move(previous);
}

TEST_F(GfxRecordingTest, FramesStartWithADepthRangeThatWebGPUTakes) {
  auto& viewport = gx::g_gxState.logicalViewport;
  const auto before = viewport;
  struct Range {
    float znear;
    float zfar;
    bool fits;
  };
  for (const auto& range : {Range{1.f, 0.f, false}, Range{0.5f, 1.5f, false}, Range{0.25f, 0.75f, true}}) {
    viewport.znear = range.znear;
    viewport.zfar = range.zfar;
    next_frame();
    const auto& commands = frame.renderPasses.front().commands;
    const auto command = std::ranges::find(commands, detail::CommandType::SetViewport, &detail::Command::type);
    EXPECT_NE(command, commands.end());
    if (command != commands.end()) {
      EXPECT_EQ(command->data.setViewport.znear, range.fits ? range.znear : 0.f);
      EXPECT_EQ(command->data.setViewport.zfar, range.fits ? range.zfar : 1.f);
    }
  }
  viewport = before;
}

TEST_F(GfxRecordingTest, FractionalViewportEdgesFollowTheActiveSampleMode) {
  auto& state = gx::g_gxState;
  auto previous = std::exchange(state, gx::GXState{});
  state.viewportPolicy = AURORA_VIEWPORT_NATIVE;
  const Viewport logical{5.5625f, 9.5625f, 12.f, 16.f, 0.25f, 0.75f};
  gx::set_logical_viewport(logical);
  const Viewport single{5.5f, 9.5f, 12.f, 16.f, 0.25f, 0.75f};
  EXPECT_EQ(state.logicalViewport, logical);
  EXPECT_EQ(state.renderViewport, single);
  next_frame();
  EXPECT_EQ(frame.renderPasses.front().commands.front().data.setViewport, single);

  gx::fifo::handle_bp(1u << 9);
  EXPECT_EQ(state.renderViewport, logical);
  gx::fifo::handle_bp(0);
  EXPECT_EQ(state.renderViewport, single);
  webgpu::g_graphicsConfig.msaaSamples = 4;
  EXPECT_EQ(gx::mapped_render_viewport(), logical);
  webgpu::g_graphicsConfig.msaaSamples = 1;

  state.renderViewportOverride = true;
  state.renderViewport = {0.5625f, 0.f, 640.f, 480.f, 0.f, 1.f};
  gx::fifo::handle_bp(1u << 9);
  EXPECT_EQ(state.renderViewport.left, 0.5625f);
  gx::set_logical_viewport(logical);
  EXPECT_FALSE(state.renderViewportOverride);
  gx::fifo::handle_bp(0);
  EXPECT_EQ(state.renderViewport, single);

  state.viewportPolicy = AURORA_VIEWPORT_FIT;
  const auto [width, height] = gx::logical_fb_size();
  webgpu::g_frameBuffer.size = webgpu::g_depthBuffer.size = {2 * width, 2 * height, 1};
  next_frame();
  const Viewport scaled{5.28125f, 9.28125f, 12.f, 16.f, 0.f, 1.f};
  gx::set_logical_viewport(scaled);
  EXPECT_EQ(state.renderViewport, gx::map_logical_viewport(scaled));
  state = std::move(previous);
}

TEST_F(GfxRecordingTest, FullViewportsReachTheEdgeAtEveryScale) {
  const auto [logicalWidth, logicalHeight] = gx::logical_fb_size();
  const gfx::Viewport full{.width = static_cast<float>(logicalWidth), .height = static_cast<float>(logicalHeight)};
  finish();
  detail::end_recording();
  // 16:9 pictures of one to nine times the size of a wii's
  for (uint32_t scale = 4; scale <= 36; ++scale) {
    const uint32_t height = logicalHeight * scale / 4;
    const uint32_t width = (height * 16 + 4) / 9;
    webgpu::g_frameBuffer.size = {width, height, 1};
    webgpu::g_depthBuffer.size = {width, height, 1};
    frame = {};
    begin_frame();
    const auto viewport = gx::map_logical_viewport(full);
    EXPECT_EQ(viewport.width, static_cast<float>(width));
    EXPECT_EQ(viewport.height, static_cast<float>(height));
    finish();
    detail::end_recording();
  }
  recordingActive = false;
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

} // namespace
} // namespace aurora::gfx
