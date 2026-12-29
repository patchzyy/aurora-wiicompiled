// The motion DLSS gets for whole frames: matching, the camera, and what is written for the shader.
#include <gtest/gtest.h>

#include "gfx/frame.hpp"
#include "gfx/frame_packet.hpp"
#include "gfx/recording.hpp"
#include "gfx/resources.hpp"
#include "gfx/temporal.hpp"
#include "gx/frame_interpolation.hpp"
#include "gx/gx.hpp"
#include "gx/scene_motion.hpp"

#include <cmath>
#include <numbers>
#include <vector>

namespace aurora::gx {
namespace {
constexpr int CourseParts = 60;
constexpr int Bones = 4;

Mat3x4<float> camera(float yaw, float x, float y, float z) {
  const float c = std::cos(yaw);
  const float s = std::sin(yaw);
  const auto turned = [&](float a, float b, float d) { return -(a * x + b * y + d * z); };
  return {{c, 0, -s, turned(c, 0, -s)}, {0, 1, 0, turned(0, 1, 0)}, {s, 0, c, turned(s, 0, c)}};
}

Mat3x4<float> placed(float yaw, float x, float y, float z) {
  const float c = std::cos(yaw);
  const float s = std::sin(yaw);
  return {{c, 0, s, x}, {0, 1, 0, y}, {-s, 0, c, z}};
}

Mat3x4<float> seen(const Mat3x4<float>& view, const Mat3x4<float>& model) {
  return Affine::from(view).after(Affine::from(model)).to_float();
}

// A frame of a race: a course, and an opponent whose kart is rigid and whose driver has bones.
struct Race {
  Mat3x4<float> view;
  float x = 0.f;
  float z = 0.f;
  bool newHelmet = false;
  uint64_t kartTexture = 1;

  [[nodiscard]] Mat3x4<float> kart() const { return seen(view, placed(0.4f, x, 0.f, z)); }
  [[nodiscard]] Mat3x4<float> bone(int index) const {
    const auto i = static_cast<float>(index);
    return seen(view, placed(0.4f + 0.1f * i, x, 60.f + 10.f * i, z));
  }
};

// The frame is complete. It has no other pictures, so nothing more is staged.
void complete_frame() {
  gfx::detail::StagingRegion nothing;
  gfx::detail::StagedRegion staged{nothing};
  std::vector<uint32_t> blocks;
  std::vector<uint32_t> vertices;
  std::vector<WGPUBindGroup> textures;
  finalize_frame_interpolation({}, staged, 1, blocks, staged, vertices, textures);
}

class SceneMotionFramesTest : public ::testing::Test {
protected:
  void SetUp() override {
    gfx::detail::resources().limits.minUniformBufferOffsetAlignment = 256;
    gfx::detail::resources().limits.minStorageBufferOffsetAlignment = 256;
    gfx::detail::testing::suppress_render_worker(true);
    gfx::temporal::detail::g_state = {.active = true, .generatedFrames = 1, .scene = {.visible = {608, 456}}};
    g_gxState.logicalViewport = {0.f, 0.f, 608.f, 456.f, 0.16f, 1.f};
  }

  void TearDown() override {
    gfx::temporal::detail::g_state = {};
    // Forgets the frames of this test.
    begin_frame_interpolation(false);
    complete_frame();
    gfx::detail::shutdown_recording();
  }

  // Where the vertices of a draw, or of one of its bones, were in the previous picture, as the shader is told.
  struct Place {
    uint32_t words = 0;
  };
  struct Places {
    Place course, kart, driver, helmet;
  };

  Place record(uint64_t geometry, uint64_t texture, uint16_t bones, bool solid, uint32_t vertices) {
    InterpolatedUniformLayout layout{.sourceUniformData = m_uniform.data(),
                                     .uniformSize = 2048,
                                     .projectionOffset = 16,
                                     .positionOffset = 80,
                                     .normalOffset = 80 + 48 * (MaxPnMtx + MaxTexMtx),
                                     .indexedMatrices = bones != 1};
    record_interpolation_draw(
        {
            .identity = make_interpolation_draw_identity(geometry * 1000, geometry * 1000 + 500, texture,
                                                         geometry * 1000 + 501),
            .projection = projection,
            .usedPnMtxMask = bones,
            .vertices = vertices,
            .solid = solid,
        },
        layout);
    const auto place = stage_motion_rows();
    EXPECT_TRUE(place);
    return {place.value_or(0)};
  }

  Places draw(const Race& race) {
    gfx::detail::shutdown_recording();
    gfx::detail::testing::suppress_render_worker(true);
    m_storage.assign(size_t{4} * 1024 * 1024, 0);
    m_frame = {};
    // One chunk right behind the other, so that a place in the storage is one in the memory.
    for (size_t at = 0; at < m_storage.size(); at += gfx::detail::StagingChunkSize) {
      m_frame.storage.chunks.push_back({.data = m_storage.data() + at, .size = gfx::detail::StagingChunkSize});
    }
    gfx::detail::begin_recording(m_frame, 0);
    begin_frame_interpolation(false);
    Places places;
    for (int i = 0; i < CourseParts; ++i) {
      const float angle = static_cast<float>(i) * 0.7f;
      const float distance = 1500.f + 200.f * static_cast<float>(i);
      g_gxState.pnMtx[0].pos = seen(
          race.view, placed(static_cast<float>(i) * 0.3f, distance * std::cos(angle), 0.f, distance * std::sin(angle)));
      const auto place = record(10 + static_cast<uint64_t>(i), 1, 1, true, 300);
      places.course = i == 0 ? place : places.course;
    }
    g_gxState.pnMtx[0].pos = race.kart();
    places.kart = record(200, race.kartTexture, 1, true, 900);
    for (int i = 0; i < Bones; ++i) {
      g_gxState.pnMtx[i].pos = race.bone(i);
    }
    places.driver = record(201, 1, 0xF, false, 1200);
    places.helmet = record(race.newHelmet ? 203 : 202, 1, 0x3, false, 200);
    complete_frame();
    motion = {};
    describe_scene_motion(motion);
    return places;
  }

  // In pixels of a 1920x1080 picture, for the origin of what was drawn.
  static Vec2<float> pixel(const float* rows) {
    return {(rows[3] / rows[11] * 0.5f + 0.5f) * 1920.f, (0.5f - rows[7] / rows[11] * 0.5f) * 1080.f};
  }
  Vec2<float> before(Place place, int bone = 0) const {
    return pixel(reinterpret_cast<const float*>(m_storage.data()) + place.words + bone * 12);
  }
  Vec2<float> pixel(const Mat3x4<float>& pose) const { return pixel(motion_rows(projection, pose).data()); }

  static void expect_near(Vec2<float> actual, Vec2<float> expected, const char* what) {
    EXPECT_NEAR(actual.x, expected.x, 0.5f) << what;
    EXPECT_NEAR(actual.y, expected.y, 0.5f) << what;
  }

  Mat4x4<float> projection{{1.5058f, 0, 0, 0}, {0, 2.7475f, 0, 0}, {0, 0, 2.6e-6f, 1.3f}, {0, 0, -1, 0}};
  gfx::temporal::Frame motion;

private:
  gfx::detail::FramePacket m_frame;
  std::vector<uint8_t> m_storage;
  std::vector<uint8_t> m_uniform = std::vector<uint8_t>(4096);
};
} // namespace

TEST_F(SceneMotionFramesTest, EverythingComesFromWhereItWas) {
  const Race first{.view = camera(0.f, 0.f, 200.f, 0.f), .x = 300.f, .z = -3000.f};
  // One of the driver's parts is another model now, and the kart has another texture (a blinking light).
  const Race second{
      .view = camera(0.02f, 0.f, 200.f, -30.f), .x = 300.f, .z = -3040.f, .newHelmet = true, .kartTexture = 2};
  draw(first);
  const auto places = draw(second);
  ASSERT_EQ(motion.views.size(), 1u);
  EXPECT_FALSE(motion.reset);
  expect_near(before(places.course), pixel(seen(first.view, placed(0.f, 1500.f, 0.f, 0.f))), "course");
  expect_near(before(places.kart), pixel(first.kart()), "kart");
  expect_near(before(places.driver, 0), pixel(first.bone(0)), "driver");
  expect_near(before(places.driver, 3), pixel(first.bone(3)), "driver's head");
  expect_near(before(places.helmet, 1), pixel(first.bone(1)), "helmet");
}

TEST_F(SceneMotionFramesTest, WhatIsPutElsewhereOnlyMovesWithTheCamera) {
  for (const bool newHelmet : {false, true}) {
    const Race first{.view = camera(0.f, 0.f, 200.f, 0.f), .x = 1200.f, .z = -5000.f};
    const Race second{.view = camera(0.f, 0.f, 200.f, -30.f), .x = -900.f, .z = -3000.f, .newHelmet = newHelmet};
    // The new place, through the previous camera.
    const Race wanted{.view = first.view, .x = second.x, .z = second.z};
    draw(first);
    const auto places = draw(second);
    EXPECT_FALSE(motion.reset);
    expect_near(before(places.kart), pixel(wanted.kart()), "kart");
    expect_near(before(places.driver, 0), pixel(wanted.bone(0)), "driver");
    expect_near(before(places.driver, 3), pixel(wanted.bone(3)), "driver's head");
    expect_near(before(places.helmet, 1), pixel(wanted.bone(1)), "helmet");
  }
}

TEST_F(SceneMotionFramesTest, AnotherCameraHasNoPast) {
  for (const bool mirror : {false, true}) {
    if (mirror) {
      projection.m0[0] = -projection.m0[0];
    }
    const auto turned_by = [&](float degrees) {
      const float yaw = degrees * std::numbers::pi_v<float> / 180.f;
      draw({.view = camera(0.f, 0.f, 200.f, 0.f), .z = -3000.f});
      draw({.view = camera(yaw, 0.f, 200.f, -30.f), .z = -3040.f});
      return motion.reset;
    };
    EXPECT_FALSE(turned_by(10.f));
    EXPECT_TRUE(turned_by(75.f));
    EXPECT_TRUE(turned_by(180.f));
    ASSERT_EQ(motion.views.size(), 1u);
    EXPECT_NEAR(motion.views[0].camera.aspectRatio, 2.7475f / 1.5058f, 1e-3f);
  }
}
} // namespace aurora::gx
