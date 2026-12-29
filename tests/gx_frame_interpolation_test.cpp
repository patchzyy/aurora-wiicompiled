#include "gx/frame_interpolation.hpp"
#include "gfx/recording.hpp"
#include "internal.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <vector>

// --- Renderer symbols frame_interpolation.cpp reaches for ---
namespace aurora {
AuroraConfig g_config{};
void log_internal(AuroraLogLevel, const char*, const char*, unsigned int) noexcept {}
} // namespace aurora

auto fmt::formatter<AuroraLogLevel>::format(AuroraLogLevel level, format_context& ctx) const
    -> format_context::iterator {
  return fmt::format_to(ctx.out(), "{}", static_cast<int>(level));
}

namespace aurora::gx {
GXState g_gxState{};
} // namespace aurora::gx

namespace aurora::gx {
namespace {
constexpr size_t kProjectionOffset = 16;
constexpr size_t kPositionOffset = kProjectionOffset + sizeof(Mat4x4<float>);
constexpr size_t kNormalOffset = kPositionOffset + sizeof(Mat3x4<float>) * (MaxPnMtx + MaxTexMtx);
constexpr size_t kUniformSize = kNormalOffset + sizeof(Mat3x4<float>) * MaxPnMtx;

Mat3x4<float> translation(float x, float y, float z) {
  return {{1.f, 0.f, 0.f, x}, {0.f, 1.f, 0.f, y}, {0.f, 0.f, 1.f, z}};
}

Mat3x4<float> rotation_z(float degrees, float x, float y, float z) {
  const float radians = degrees * 3.14159265f / 180.f;
  const float c = std::cos(radians);
  const float s = std::sin(radians);
  return {{c, -s, 0.f, x}, {s, c, 0.f, y}, {0.f, 0.f, 1.f, z}};
}

Mat4x4<float> projection(float depthOffset = 0.f) {
  return {{1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, -1.f, depthOffset}, {0.f, 0.f, -1.f, 0.f}};
}

struct Draw {
  HashType geometry = 1;
  HashType texture = 1;
  std::vector<Mat3x4<float>> slots; // one entry: ordinary draw; more: matrix palette
  Mat4x4<float> projection = gx::projection();
  bool palette = false;
  // After it the game copies what it has drawn, and keeps that picture or makes it anew in every frame.
  std::optional<bool> copied;
};

// A frame's staging, in plain memory.
class PlainBytes final : public gfx::StagedBytes {
public:
  std::optional<uint32_t> reserve(size_t size, size_t alignment, size_t spare) override {
    const size_t begin = AURORA_ALIGN(m_bytes.size(), alignment);
    if (begin + size + spare > capacity) {
      return std::nullopt;
    }
    m_bytes.resize(begin + size);
    return static_cast<uint32_t>(begin);
  }
  void write(size_t offset, const void* data, size_t size) noexcept override {
    std::memcpy(m_bytes.data() + offset, data, size);
  }
  uint32_t append(const std::span<const uint8_t> data) {
    const auto offset = static_cast<uint32_t>(m_bytes.size());
    m_bytes.insert(m_bytes.end(), data.begin(), data.end());
    return offset;
  }
  void clear() { m_bytes.clear(); }
  const uint8_t* at(size_t offset) const { return m_bytes.data() + offset; }

  size_t capacity = SIZE_MAX;

private:
  std::vector<uint8_t> m_bytes;
};

class FrameInterpolationTest : public ::testing::Test {
protected:
  void SetUp() override {
    set_frame_interpolation_fps(120);
    // Two frames flush any history left by an earlier test.
    run_frame({});
    run_frame({});
  }
  void TearDown() override { set_frame_interpolation_fps(0); }

  // Records a frame that is shown at `weights` and returns, per draw, the block its first picture is drawn with.
  std::vector<const uint8_t*> run_frame(const std::vector<Draw>& draws, std::vector<float> weights = {0.5f, 1.f}) {
    m_uniforms.clear();
    m_own.clear();
    begin_frame_interpolation(true);
    for (const Draw& draw : draws) {
      const bool indexed = draw.palette || draw.slots.size() > 1;
      std::vector<uint8_t> uniform(kUniformSize);
      std::memcpy(uniform.data() + kProjectionOffset, &draw.projection, sizeof(draw.projection));
      uint16_t mask = 0;
      for (size_t slot = 0; slot < draw.slots.size(); ++slot) {
        g_gxState.pnMtx[slot].pos = draw.slots[slot];
        g_gxState.pnMtx[slot].nrm = draw.slots[slot];
        std::memcpy(uniform.data() + kPositionOffset + slot * sizeof(Mat3x4<float>), &draw.slots[slot],
                    sizeof(Mat3x4<float>));
        std::memcpy(uniform.data() + kNormalOffset + slot * sizeof(Mat3x4<float>), &draw.slots[slot],
                    sizeof(Mat3x4<float>));
        mask |= 1u << slot;
      }
      g_gxState.currentPnMtx = 0;
      m_own.push_back(m_uniforms.append(uniform));
      const uint32_t number = record_interpolation_draw(
          make_interpolation_draw_identity(draw.geometry, 7, draw.texture, indexed ? 3 : 0), draw.projection, mask,
          InterpolatedUniformLayout{
              .sourceUniformData = uniform.data(),
              .uniformSize = kUniformSize,
              .stagedOffset = m_own.back(),
              .projectionOffset = kProjectionOffset,
              .positionOffset = kPositionOffset,
              .normalOffset = kNormalOffset,
              .indexedMatrices = indexed,
          });
      EXPECT_EQ(number + 1, m_own.size());
      if (draw.copied) {
        note_interpolation_copy(*draw.copied);
      }
    }
    m_moves = finalize_frame_interpolation(weights, m_uniforms, 256, m_copies);
    std::vector<const uint8_t*> staged;
    for (size_t draw = 0; draw < draws.size(); ++draw) {
      staged.push_back(block(draw, 0, weights.size()));
    }
    return staged;
  }

  // The block a draw has in a picture: a copy of its own, or the frame's.
  const uint8_t* block(size_t draw, size_t picture, size_t pictures) const {
    const uint32_t copy = picture + 1 < pictures ? m_copies[picture * m_own.size() + draw] : NoBlendedCopy;
    return m_uniforms.at(copy != NoBlendedCopy ? copy : m_own[draw]);
  }

  PlainBytes m_uniforms;
  std::vector<uint32_t> m_own;
  std::vector<uint32_t> m_copies;
  bool m_moves = false;
};

Mat3x4<float> staged_position(const uint8_t* uniform, size_t slot = 0) {
  Mat3x4<float> matrix{};
  std::memcpy(static_cast<void*>(&matrix), uniform + kPositionOffset + slot * sizeof(Mat3x4<float>), sizeof(matrix));
  return matrix;
}

Mat4x4<float> staged_projection(const uint8_t* uniform) {
  Mat4x4<float> matrix{};
  std::memcpy(static_cast<void*>(&matrix), uniform + kProjectionOffset, sizeof(matrix));
  return matrix;
}

TEST_F(FrameInterpolationTest, AnimatedTextureKeepsDrawHistory) {
  run_frame({{.texture = 10, .slots = {translation(0.f, 0.f, -500.f)}}});
  const auto staged = run_frame({{.texture = 11, .slots = {translation(100.f, 0.f, -500.f)}}});
  EXPECT_NEAR(staged_position(staged[0]).m0.w(), 50.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, EveryPictureShowsItsOwnMoment) {
  // As on a 165 Hz display: three pictures, the last of which is the frame itself before its end.
  run_frame({{.slots = {translation(0.f, 0.f, -500.f)}}});
  run_frame({{.slots = {translation(100.f, 0.f, -500.f)}}}, {0.1f, 0.45f, 0.82f});
  EXPECT_NEAR(staged_position(block(0, 0, 3)).m0.w(), 10.f, 1e-3f);
  EXPECT_NEAR(staged_position(block(0, 1, 3)).m0.w(), 45.f, 1e-3f);
  EXPECT_NEAR(staged_position(block(0, 2, 3)).m0.w(), 82.f, 1e-3f);
  // The next frame starts from where the object was, not from what was shown.
  run_frame({{.slots = {translation(200.f, 0.f, -500.f)}}}, {0.5f});
  EXPECT_NEAR(staged_position(block(0, 0, 1)).m0.w(), 150.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, PicturesThatTheGameKeepsShowTheFrame) {
  // An icon, and after its copy the scene.
  const auto icon = [](float x, bool kept) { return Draw{.slots = {translation(x, 0.f, -500.f)}, .copied = kept}; };
  const auto scene = [](float x) { return Draw{.geometry = 2, .slots = {translation(x, 0.f, -500.f)}}; };
  run_frame({icon(0.f, true), scene(0.f)});
  run_frame({icon(10.f, true), scene(-10.f)}, {0.3f, 0.7f});
  EXPECT_EQ(m_copies[0], NoBlendedCopy);
  EXPECT_EQ(staged_position(block(0, 1, 2)).m0.w(), 10.f);
  EXPECT_NEAR(staged_position(block(1, 0, 2)).m0.w(), -3.f, 1e-3f);
  EXPECT_NEAR(staged_position(block(1, 1, 2)).m0.w(), -7.f, 1e-3f);
  // Nothing goes on from a kept picture, so that something like it is new.
  run_frame({icon(50.f, false), scene(-20.f)}, {0.3f, 0.7f});
  EXPECT_EQ(m_copies[0], NoBlendedCopy);
  run_frame({icon(60.f, false), scene(-30.f)}, {0.3f, 0.7f});
  EXPECT_NEAR(staged_position(block(0, 0, 2)).m0.w(), 53.f, 1e-3f);
  // And it takes nothing from something that looks like it.
  run_frame({icon(61.f, true), icon(80.f, false), scene(-40.f)}, {0.3f, 0.7f});
  EXPECT_EQ(m_copies[0], NoBlendedCopy);
  EXPECT_NEAR(staged_position(block(1, 0, 2)).m0.w(), 66.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, WhatDoesNotMoveNeedsNoCopy) {
  const Draw still{.slots = {translation(5.f, 6.f, -500.f)}};
  run_frame({still, {.geometry = 2, .slots = {translation(0.f, 0.f, -500.f)}}});
  run_frame({still, {.geometry = 2, .slots = {translation(10.f, 0.f, -500.f)}}});
  EXPECT_EQ(m_copies[0], NoBlendedCopy);
  EXPECT_NE(m_copies[1], NoBlendedCopy);
  EXPECT_TRUE(m_moves);
  run_frame({still});
  run_frame({still});
  EXPECT_FALSE(m_moves);
}

TEST_F(FrameInterpolationTest, WithoutRoomForItsCopiesADrawShowsTheEndOfTheFrame) {
  // The block of the frame, one copy, and behind it as much as the largest block takes.
  constexpr size_t Copy = AURORA_ALIGN(kUniformSize, 256);
  constexpr size_t Enough = 2 * Copy + MaxUniformSize;
  for (const size_t capacity : {Enough, Enough - 1}) {
    m_uniforms.capacity = SIZE_MAX;
    run_frame({{.slots = {translation(0.f, 0.f, -500.f)}}});
    m_uniforms.capacity = capacity;
    run_frame({{.slots = {translation(100.f, 0.f, -500.f)}}}, {0.25f, 0.9f});
    EXPECT_EQ(m_copies[0] != NoBlendedCopy, capacity == Enough);
    EXPECT_NEAR(staged_position(block(0, 0, 2)).m0.w(), capacity == Enough ? 25.f : 100.f, 1e-3f);
    EXPECT_NEAR(staged_position(block(0, 1, 2)).m0.w(), capacity == Enough ? 90.f : 100.f, 1e-3f);
  }
}

TEST_F(FrameInterpolationTest, AFrameThatIsNotShownStillCounts) {
  // A display slower than the game.
  run_frame({{.slots = {translation(0.f, 0.f, -500.f)}}});
  run_frame({{.slots = {translation(100.f, 0.f, -500.f)}}}, {});
  EXPECT_NEAR(staged_position(m_uniforms.at(m_own[0])).m0.w(), 100.f, 1e-3f);
  run_frame({{.slots = {translation(200.f, 0.f, -500.f)}}}, {0.25f});
  EXPECT_NEAR(staged_position(block(0, 0, 1)).m0.w(), 125.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, SwappedTexturesStayOnTheirOwnInstance) {
  // Two static look-alikes whose textures trade places, like a flashing animation.
  run_frame({{.texture = 10, .slots = {translation(0.f, 0.f, -500.f)}},
             {.texture = 11, .slots = {translation(1200.f, 0.f, -500.f)}}});
  const auto staged = run_frame({{.texture = 11, .slots = {translation(0.f, 0.f, -500.f)}},
                                 {.texture = 10, .slots = {translation(1200.f, 0.f, -500.f)}}});
  EXPECT_NEAR(staged_position(staged[0]).m0.w(), 0.f, 1e-3f);
  EXPECT_NEAR(staged_position(staged[1]).m0.w(), 1200.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, PanKeepsLookAlikesOnTheirOwnTextures) {
  // The first frame of a pan has no motion history; nearest-first would cross the two.
  // A third look-alike far away animates its texture meanwhile.
  run_frame({{.texture = 10, .slots = {translation(0.f, 0.f, -500.f)}},
             {.texture = 11, .slots = {translation(100.f, 0.f, -500.f)}},
             {.texture = 12, .slots = {translation(3000.f, 0.f, -500.f)}}});
  const auto staged = run_frame({{.texture = 10, .slots = {translation(90.f, 0.f, -500.f)}},
                                 {.texture = 11, .slots = {translation(190.f, 0.f, -500.f)}},
                                 {.texture = 13, .slots = {translation(3090.f, 0.f, -500.f)}}});
  EXPECT_NEAR(staged_position(staged[0]).m0.w(), 45.f, 1e-3f);
  EXPECT_NEAR(staged_position(staged[1]).m0.w(), 145.f, 1e-3f);
  EXPECT_NEAR(staged_position(staged[2]).m0.w(), 3045.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, FlashingLookAlikeKeepsItsHistoryWhileANeighborMoves) {
  run_frame({{.texture = 10, .slots = {translation(70.f, 27.f, -500.f)}},
             {.texture = 11, .slots = {translation(59.f, 10.f, -500.f)}}});
  const auto staged = run_frame({{.texture = 11, .slots = {translation(70.f, 27.f, -500.f)}},
                                 {.texture = 11, .slots = {translation(67.f, 29.f, -500.f)}}});
  EXPECT_NEAR(staged_position(staged[0]).m0.w(), 70.f, 1e-3f);
  EXPECT_NEAR(staged_position(staged[1]).m0.w(), 63.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, CoLocatedLayersKeepTheirTexturePartner) {
  // Same mesh and transform, told apart only by texture and a projection depth offset.
  const Draw base{.texture = 10, .slots = {translation(0.f, 0.f, -500.f)}, .projection = projection(0.f)};
  const Draw decal{.texture = 11, .slots = {translation(0.f, 0.f, -500.f)}, .projection = projection(-0.5f)};
  run_frame({base, decal});
  const auto staged = run_frame({decal, base});
  EXPECT_FLOAT_EQ(staged_projection(staged[0]).m2.w(), -0.5f);
  EXPECT_FLOAT_EQ(staged_projection(staged[1]).m2.w(), 0.f);
}

TEST_F(FrameInterpolationTest, AnimationResetKeepsTheWholeMeshAtFullSize) {
  // A symmetric part whose animation loops with a 120 degree jump, dragging its parent 60
  // degrees; an unrelated mesh turning slowly in the same frame.
  const auto rest = rotation_z(0.f, 0.f, 0.f, -500.f);
  run_frame({{.geometry = 1, .slots = {rest, rest}}, {.geometry = 2, .slots = {rest, rest}}});
  const auto staged = run_frame({{.geometry = 1,
                                  .slots = {rotation_z(60.f, 20.f, 0.f, -500.f), rotation_z(120.f, 20.f, 0.f, -500.f)}},
                                 {.geometry = 2,
                                  .slots = {rotation_z(10.f, 20.f, 0.f, -500.f), rotation_z(10.f, 20.f, 0.f, -500.f)}}});

  for (const auto& [slot, degrees] : {std::pair{size_t{0}, 60.f}, std::pair{size_t{1}, 120.f}}) {
    const auto reset = staged_position(staged[0], slot);
    const auto expected = rotation_z(degrees, 10.f, 0.f, -500.f);
    for (size_t column = 0; column < 3; ++column) {
      EXPECT_NEAR(reset.m0[column], expected.m0[column], 1e-5f);
      EXPECT_NEAR(reset.m1[column], expected.m1[column], 1e-5f);
    }
    EXPECT_NEAR(reset.m0.w(), 10.f, 1e-4f);
  }

  const auto blended = staged_position(staged[1], 0);
  const auto current = rotation_z(10.f, 0.f, 0.f, 0.f);
  EXPECT_NEAR(blended.m0.x(), (1.f + current.m0.x()) * 0.5f, 1e-5f);
  EXPECT_NEAR(blended.m1.x(), current.m1.x() * 0.5f, 1e-5f);
  EXPECT_NEAR(blended.m0.w(), 10.f, 1e-4f);
}

TEST_F(FrameInterpolationTest, ChunksSharingATurnedBoneAgree) {
  // A mesh split into two draws; the second chunk only uses the spinning bone.
  const auto spinBefore = rotation_z(0.f, 0.f, 0.f, -500.f);
  const auto spinAfter = rotation_z(120.f, 20.f, 0.f, -500.f);
  const auto slowBefore = rotation_z(0.f, 50.f, 0.f, -500.f);
  const auto slowAfter = rotation_z(10.f, 70.f, 0.f, -500.f);
  run_frame({{.geometry = 1, .slots = {spinBefore, slowBefore}}, {.geometry = 2, .slots = {spinBefore}, .palette = true}});
  const auto staged =
      run_frame({{.geometry = 1, .slots = {spinAfter, slowAfter}}, {.geometry = 2, .slots = {spinAfter}, .palette = true}});
  const auto first = staged_position(staged[0], 0);
  const auto second = staged_position(staged[1], 0);
  EXPECT_NEAR(first.m0.w(), 10.f, 1e-4f);
  EXPECT_NEAR(second.m0.w(), 10.f, 1e-4f);
  EXPECT_NEAR(second.m0.x(), first.m0.x(), 1e-6f);
}

TEST_F(FrameInterpolationTest, ResetReachesChunksJoinedThroughOtherChunks) {
  // Chunks [A, B] and [B, C] of one mesh; only A turns past 90 degrees.
  const auto a = rotation_z(120.f, 20.f, 0.f, -500.f);
  const auto b = rotation_z(60.f, 70.f, 0.f, -500.f);
  const auto c = rotation_z(60.f, 120.f, 0.f, -500.f);
  run_frame({{.geometry = 1, .slots = {rotation_z(0.f, 0.f, 0.f, -500.f), rotation_z(0.f, 50.f, 0.f, -500.f)}},
             {.geometry = 2, .slots = {rotation_z(0.f, 50.f, 0.f, -500.f), rotation_z(0.f, 100.f, 0.f, -500.f)}}});
  const auto staged = run_frame({{.geometry = 1, .slots = {a, b}}, {.geometry = 2, .slots = {b, c}}});
  const auto joined = staged_position(staged[1], 1);
  EXPECT_NEAR(joined.m0.x(), c.m0.x(), 1e-5f);
  EXPECT_NEAR(joined.m1.x(), c.m1.x(), 1e-5f);
  EXPECT_NEAR(joined.m0.w(), 110.f, 1e-4f);
}

TEST_F(FrameInterpolationTest, HiddenBonesDoNotJoinMeshes) {
  const Mat3x4<float> hidden{};
  const auto slow = rotation_z(30.f, 70.f, 0.f, -500.f);
  run_frame({{.geometry = 1, .slots = {rotation_z(0.f, 0.f, 0.f, -500.f), hidden}},
             {.geometry = 2, .slots = {rotation_z(0.f, 50.f, 0.f, -500.f), hidden}}});
  const auto staged = run_frame(
      {{.geometry = 1, .slots = {rotation_z(120.f, 20.f, 0.f, -500.f), hidden}}, {.geometry = 2, .slots = {slow, hidden}}});
  EXPECT_NEAR(staged_position(staged[1], 0).m0.x(), (1.f + slow.m0.x()) * 0.5f, 1e-5f);
}

TEST_F(FrameInterpolationTest, SharedBoneVotesOnceForAViewFlip) {
  // Five chunks share one spinning bone; the mesh's other bone turns slowly, so the view
  // did not flip and the spinning bone still blends its translation.
  const auto spinBefore = rotation_z(0.f, 0.f, 0.f, -500.f);
  const auto spinAfter = rotation_z(120.f, 20.f, 0.f, -500.f);
  std::vector<Draw> before;
  std::vector<Draw> after;
  for (HashType geometry = 1; geometry <= 5; ++geometry) {
    before.push_back({.geometry = geometry, .slots = {spinBefore}, .palette = true});
    after.push_back({.geometry = geometry, .slots = {spinAfter}, .palette = true});
  }
  before.push_back({.geometry = 6, .slots = {spinBefore, rotation_z(0.f, 50.f, 0.f, -500.f)}});
  after.push_back({.geometry = 6, .slots = {spinAfter, rotation_z(10.f, 70.f, 0.f, -500.f)}});
  run_frame(before);
  const auto staged = run_frame(after);
  EXPECT_NEAR(staged_position(staged[0], 0).m0.w(), 10.f, 1e-4f);
}

TEST_F(FrameInterpolationTest, PaletteTurningAsAWholeRepeatsTheCurrentPose) {
  // Every slot turning together is the view flipping; blending translations would sweep
  // the mesh through the camera.
  run_frame({{.slots = {rotation_z(0.f, 300.f, 0.f, -500.f), rotation_z(0.f, 340.f, 0.f, -500.f)}}});
  const auto staged =
      run_frame({{.slots = {rotation_z(180.f, -300.f, 0.f, -500.f), rotation_z(180.f, -340.f, 0.f, -500.f)}}});
  EXPECT_NEAR(staged_position(staged[0], 0).m0.w(), -300.f, 1e-4f);
  EXPECT_NEAR(staged_position(staged[0], 1).m0.w(), -340.f, 1e-4f);
  EXPECT_NEAR(staged_position(staged[0], 1).m0.x(), -1.f, 1e-5f);
}

TEST_F(FrameInterpolationTest, ViewFlipFreezesChunksJoinedToTheFlippedMesh) {
  // The second chunk only shares the one bone that did not turn.
  std::vector<Mat3x4<float>> before;
  std::vector<Mat3x4<float>> after;
  for (int bone = 0; bone < 4; ++bone) {
    before.push_back(rotation_z(0.f, 300.f + 40.f * bone, 0.f, -500.f));
    after.push_back(rotation_z(180.f, -300.f - 40.f * bone, 0.f, -500.f));
  }
  before.push_back(translation(50.f, 0.f, -500.f));
  after.push_back(translation(70.f, 0.f, -500.f));
  run_frame({{.geometry = 1, .slots = before}, {.geometry = 2, .slots = {before.back()}, .palette = true}});
  const auto staged = run_frame({{.geometry = 1, .slots = after}, {.geometry = 2, .slots = {after.back()}, .palette = true}});
  EXPECT_NEAR(staged_position(staged[0], 4).m0.w(), 70.f, 1e-4f);
  EXPECT_NEAR(staged_position(staged[1], 0).m0.w(), 70.f, 1e-4f);
}

TEST_F(FrameInterpolationTest, HiddenBoneDoesNotHideAViewFlip) {
  const Mat3x4<float> hidden{};
  run_frame({{.slots = {rotation_z(0.f, 300.f, 0.f, -500.f), hidden, rotation_z(0.f, 340.f, 0.f, -500.f)}}});
  const auto staged = run_frame(
      {{.slots = {rotation_z(180.f, -300.f, 0.f, -500.f), hidden, rotation_z(180.f, -340.f, 0.f, -500.f)}}});
  EXPECT_NEAR(staged_position(staged[0], 0).m0.w(), -300.f, 1e-4f);
  EXPECT_NEAR(staged_position(staged[0], 2).m0.w(), -340.f, 1e-4f);
}

TEST(FrameInterpolationTransform, IndexedSlotTurnedPastNinetyDegreesKeepsCurrentBasis) {
  Mat3x4<float> output{};
  const auto previous = rotation_z(0.f, 0.f, 0.f, 0.f);
  const auto current = rotation_z(135.f, 40.f, 0.f, 0.f);
  ASSERT_TRUE(interpolate_indexed_transform(previous, current, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), current.m0.x(), 1e-6f);
  EXPECT_NEAR(output.m1.x(), current.m1.x(), 1e-6f);
  EXPECT_NEAR(output.m0.w(), 20.f, 1e-5f);

  const auto gentle = rotation_z(60.f, 40.f, 0.f, 0.f);
  ASSERT_TRUE(interpolate_indexed_transform(previous, gentle, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), (1.f + gentle.m0.x()) * 0.5f, 1e-6f);
}

TEST(FrameInterpolationTransform, IndexedTurnIsFoundThroughAScaleChange) {
  const Mat3x4<float> previous{{1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 1.f, 0.f}};
  const Mat3x4<float> current{{-20.f, 0.f, 0.f, 0.f}, {0.f, -20.f, 0.f, 0.f}, {0.f, 0.f, 20.f, 0.f}};
  Mat3x4<float> output{};
  ASSERT_TRUE(interpolate_indexed_transform(previous, current, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), -20.f, 1e-5f);
}

TEST(FrameInterpolationTransform, FlattenedBoneTurnIsStillFound) {
  // 120 degrees about the diagonal, with one axis squashed to 1%.
  const Mat3x4<float> previous{{1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.01f, 0.f}};
  const Mat3x4<float> current{{0.f, 0.f, 0.01f, 0.f}, {1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}};
  Mat3x4<float> output{};
  ASSERT_TRUE(interpolate_indexed_transform(previous, current, 0.5f, output));
  EXPECT_NEAR(output.m1.x(), 1.f, 1e-6f);
  EXPECT_NEAR(output.m0.x(), 0.f, 1e-6f);
}

TEST(FrameInterpolationTransform, IndexedTurnIsMeasuredByAngleNotByColumn) {
  // 100 degrees about the (1,1,1) diagonal keeps every basis column within 90 degrees.
  const float angle = 100.f * 3.14159265f / 180.f;
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  const float k = 1.f / std::sqrt(3.f);
  const float t = 1.f - c;
  const Mat3x4<float> current{{t * k * k + c, t * k * k - s * k, t * k * k + s * k, 40.f},
                              {t * k * k + s * k, t * k * k + c, t * k * k - s * k, 0.f},
                              {t * k * k - s * k, t * k * k + s * k, t * k * k + c, 0.f}};
  Mat3x4<float> output{};
  ASSERT_TRUE(interpolate_indexed_transform(rotation_z(0.f, 0.f, 0.f, 0.f), current, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), current.m0.x(), 1e-6f);
  EXPECT_NEAR(output.m0.w(), 20.f, 1e-5f);
}

TEST(FrameInterpolationTransform, IndexedShearAndMirrorAreJudgedByTheirColumns) {
  // A sheared basis turned 80 degrees: no column swings past 90, so it still blends.
  const float c = std::cos(80.f * 3.14159265f / 180.f);
  const float s = std::sin(80.f * 3.14159265f / 180.f);
  const Mat3x4<float> sheared{{1.f, 0.f, 1.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.2f, 0.f}};
  const Mat3x4<float> turned{{c, -s, c, 0.f}, {s, c, s, 0.f}, {0.f, 0.f, 0.2f, 0.f}};
  Mat3x4<float> output{};
  ASSERT_TRUE(interpolate_indexed_transform(sheared, turned, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), (1.f + c) * 0.5f, 1e-6f);

  // A mirrored axis would collapse to nothing at the midpoint.
  const Mat3x4<float> mirrored{{-1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 1.f, 0.f}};
  ASSERT_TRUE(interpolate_indexed_transform(rotation_z(0.f, 0.f, 0.f, 0.f), mirrored, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), -1.f, 1e-6f);
}

TEST(FrameInterpolationTransform, SmallShearChangingSignStillBlends) {
  // A projected shadow whose slight shear crosses zero has not turned.
  const Mat3x4<float> previous{{1.f, 0.f, 0.01f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const Mat3x4<float> current{{1.f, 0.f, -0.01f, 20.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  Mat3x4<float> output{};
  // An ordinary draw keeps blending even when the shear is large.
  const Mat3x4<float> sheared{{1.f, 0.f, 0.12f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const Mat3x4<float> flipped{{1.f, 0.f, -0.12f, 20.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  ASSERT_TRUE(interpolate_transform(sheared, flipped, 0.5f, output));
  EXPECT_NEAR(output.m0.z(), 0.f, 1e-6f);
  EXPECT_NEAR(output.m0.w(), 10.f, 1e-5f);
  ASSERT_TRUE(interpolate_indexed_transform(previous, current, 0.5f, output));
  EXPECT_NEAR(output.m0.z(), 0.f, 1e-6f);
  EXPECT_NEAR(output.m0.w(), 10.f, 1e-5f);
}
} // namespace
} // namespace aurora::gx
