#include "gfx/temporal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

namespace aurora::gfx::temporal {
namespace {
using webgpu::dlss::Mode;
using webgpu::dlss::Size;

PlanInput input_for(Mode mode, uint32_t generatedFrames, Vec2<uint32_t> picture, Vec2<uint32_t> framebuffer = {1, 1}) {
  return {
      .mode = mode,
      .generatedFrames = generatedFrames,
      .efb = {640, 528},
      .visibleEfb = {608, 456},
      .framebuffer = framebuffer,
      .picture = picture,
  };
}

void expect_whole_edges(const Layer& layer) {
  // What the display copy shows ends on whole pixels, so nothing at the edge is left half covered.
  EXPECT_EQ(static_cast<uint32_t>(std::lround(608.f * layer.scale.x)), layer.visible.x);
  EXPECT_EQ(static_cast<uint32_t>(std::lround(456.f * layer.scale.y)), layer.visible.y);
  EXPECT_NEAR(608.f * layer.scale.x, static_cast<float>(layer.visible.x), 1e-2f);
  EXPECT_NEAR(456.f * layer.scale.y, static_cast<float>(layer.visible.y), 1e-2f);
  EXPECT_GE(static_cast<float>(layer.target.x) + 1e-2f, 640.f * layer.scale.x);
  EXPECT_GE(static_cast<float>(layer.target.y) + 1e-2f, 528.f * layer.scale.y);
}
} // namespace

TEST(TemporalPlan, RendersTheVisiblePictureInTheAskedSize) {
  const std::pair<Mode, Size> expected[]{
      {Mode::DLAA, {5120, 2160}},        {Mode::Quality, {3413, 1440}},         {Mode::Balanced, {2970, 1253}},
      {Mode::Performance, {2560, 1080}}, {Mode::UltraPerformance, {1707, 720}},
  };
  for (const auto& [mode, size] : expected) {
    const auto plan = make_plan(input_for(mode, 0, {5120, 2160}));
    EXPECT_EQ(plan.setup.render, size);
    EXPECT_EQ(plan.setup.guides, size);
    EXPECT_EQ(plan.setup.output, (Size{5120, 2160}));
    EXPECT_EQ(plan.scene.visible, (Vec2<uint32_t>{size.width, size.height}));
    EXPECT_EQ(plan.output.visible, (Vec2<uint32_t>{5120, 2160}));
    expect_whole_edges(plan.scene);
    expect_whole_edges(plan.output);
  }
}

TEST(TemporalPlan, KeepsWholeEdgesInAnyWindow) {
  for (const auto picture :
       {Vec2<uint32_t>{854, 480}, {1280, 720}, {1920, 1080}, {2560, 1440}, {3440, 1440}, {1001, 777}}) {
    for (const auto mode : {Mode::DLAA, Mode::Quality, Mode::Balanced, Mode::Performance, Mode::UltraPerformance}) {
      const auto plan = make_plan(input_for(mode, 0, picture));
      expect_whole_edges(plan.scene);
      expect_whole_edges(plan.output);
    }
  }
}

TEST(TemporalPlan, SuitsJitterAndDetailToTheScale) {
  const auto dlaa = make_plan(input_for(Mode::DLAA, 0, {1920, 1080}));
  EXPECT_EQ(dlaa.jitterPhases, 8u);
  EXPECT_FLOAT_EQ(dlaa.mipBias, -1.f);
  const auto performance = make_plan(input_for(Mode::Performance, 0, {1920, 1080}));
  EXPECT_EQ(performance.jitterPhases, 32u);
  EXPECT_FLOAT_EQ(performance.mipBias, -2.f);
}

TEST(TemporalPlan, FrameGenerationAloneKeepsTheFramebuffer) {
  const auto plan = make_plan(input_for(Mode::Off, 3, {5120, 2160}, {8192, 3456}));
  EXPECT_EQ(plan.output.target, (Vec2<uint32_t>{8192, 3456}));
  EXPECT_EQ(plan.scene.target, plan.output.target);
  EXPECT_EQ(plan.setup.mode, Mode::Off);
  EXPECT_EQ(plan.setup.generatedFrames, 3u);
  EXPECT_EQ(plan.setup.picture, (Size{5120, 2160}));
  // Not finer than the picture, whatever the framebuffer.
  EXPECT_EQ(plan.setup.guides, (Size{5120, 2160}));
}

TEST(TemporalPlan, JitterStaysInsideThePixelAndDoesNotRepeat) {
  for (const uint32_t phases : {8u, 18u, 72u}) {
    std::set<std::pair<float, float>> seen;
    float sumX = 0.f;
    float sumY = 0.f;
    for (uint32_t i = 0; i < phases; ++i) {
      const auto offset = jitter_offset(i, phases);
      EXPECT_GT(offset.x, -0.5f);
      EXPECT_LT(offset.x, 0.5f);
      EXPECT_GT(offset.y, -0.5f);
      EXPECT_LT(offset.y, 0.5f);
      seen.emplace(offset.x, offset.y);
      sumX += offset.x;
      sumY += offset.y;
    }
    EXPECT_EQ(seen.size(), phases);
    EXPECT_NEAR(sumX / static_cast<float>(phases), 0.f, 0.07f);
    EXPECT_NEAR(sumY / static_cast<float>(phases), 0.f, 0.07f);
    EXPECT_EQ(jitter_offset(phases, phases), jitter_offset(0, phases));
  }
}

TEST(TemporalPlan, ViewsMeetOnWholePixels) {
  // Two players one above the other, in a picture with an odd number of rows.
  const auto upper = on_whole_pixels({0.f, 0.f, 1137.0001f, 320.5f, 0.16f, 1.f}, EfbLayer::Scene);
  const auto lower = on_whole_pixels({0.f, 320.5f, 1136.9999f, 320.5f, 0.16f, 1.f}, EfbLayer::Scene);
  EXPECT_EQ(upper.width, 1137.f);
  EXPECT_EQ(lower.width, 1137.f);
  EXPECT_EQ(upper.top, 0.f);
  EXPECT_EQ(upper.top + upper.height, lower.top);
  EXPECT_EQ(lower.top + lower.height, 641.f);
  EXPECT_EQ(upper.znear, 0.16f);
  EXPECT_EQ(upper.zfar, 1.f);

  // The 2D layers stay where they are, but for rounding errors.
  const auto hud = on_whole_pixels({0.f, 320.5f, 1136.9999f, 320.5f, 0.f, 1.f}, EfbLayer::Output);
  EXPECT_EQ(hud.top, 320.5f);
  EXPECT_EQ(hud.width, 1137.f);
  EXPECT_EQ(hud.height, 320.5f);
}

TEST(TemporalPlan, TheTwoLayersEndTogetherWithoutSuperResolution) {
  bool different = false;
  for (const auto framebuffer :
       {Vec2<uint32_t>{640, 528}, {1408, 792}, {1920, 1080}, {2503, 1056}, {2560, 1440}, {6640, 2737}, {853, 480}}) {
    const auto plan = make_plan(input_for(Mode::Off, 1, {1920, 1080}, framebuffer));
    const Viewport all{0.f, 0.f, 608.f * plan.output.scale.x, 456.f * plan.output.scale.y, 0.f, 1.f};
    const auto overlay = on_whole_pixels(all, EfbLayer::Scene);
    EXPECT_EQ(overlay.width, static_cast<float>(plan.output.visible.x));
    EXPECT_EQ(overlay.height, static_cast<float>(plan.output.visible.y));
    const auto alone = on_whole_pixels(all, EfbLayer::Output);
    different |= alone.width != overlay.width || alone.height != overlay.height;
  }
  // The rule for other frames would leave a row or column of the scene uncovered.
  EXPECT_TRUE(different);
}

TEST(TemporalPlan, GeneratesAsManyPicturesAsTheCardKeepsUpWith) {
  const auto feed = [](GenerationBudget& budget, bool keptUp, int frames) {
    for (int i = 0; i < frames; ++i) {
      budget.note(keptUp);
    }
    return budget.count();
  };
  GenerationBudget budget{5};
  EXPECT_EQ(feed(budget, true, 1000), 5u);
  // A hitch now and then changes nothing.
  for (int i = 0; i < 20; ++i) {
    EXPECT_EQ(feed(budget, false, 1), 5u);
    EXPECT_EQ(feed(budget, true, 40), 5u);
  }
  // A card that is behind most of the time does.
  feed(budget, false, 3);
  EXPECT_EQ(budget.count(), 4u);
  for (int i = 0; i < 3; ++i) {
    budget.note(false);
    feed(budget, true, 10);
  }
  EXPECT_EQ(budget.count(), 3u);
  EXPECT_EQ(feed(budget, false, 100), 1u);
  // More are tried after a while, one at a time.
  const auto frames_until_more = [&] {
    const uint32_t before = budget.count();
    int frames = 0;
    while (budget.count() == before && frames < 100000) {
      budget.note(true);
      ++frames;
    }
    return frames;
  };
  const int patience = frames_until_more();
  EXPECT_EQ(budget.count(), 2u);
  EXPECT_EQ(patience, 300);
  // The longer the more often that was in vain.
  int longer = patience;
  for (int i = 0; i < 10; ++i) {
    feed(budget, false, 3);
    EXPECT_EQ(budget.count(), 1u);
    const int next = frames_until_more();
    EXPECT_EQ(next, std::min(longer * 2, 7200));
    longer = next;
  }
  // Once all of them worked for a while, that is forgotten.
  EXPECT_EQ(feed(budget, true, 7200 * 5), 5u);
  EXPECT_EQ(feed(budget, false, 100), 1u);
  EXPECT_EQ(frames_until_more(), patience);
}

TEST(TemporalPlan, ComesBackSoonAfterAShortOverload) {
  for (uint32_t wanted = 2; wanted <= 5; ++wanted) {
    GenerationBudget budget{wanted};
    for (int i = 0; i < 24; ++i) {
      budget.note(false);
    }
    EXPECT_EQ(budget.count(), 1u);
    int frames = 0;
    while (budget.count() < wanted && frames < 100000) {
      // With a hitch every 45 seconds, too.
      budget.note(++frames % 2700 != 0);
    }
    EXPECT_LE(frames, 300 * static_cast<int>(wanted - 1));
  }
}

namespace {
SceneView scene_view(float left, float top, float width, float height, uint64_t vertices = 1000) {
  return {.area = {left, top, width, height, 0.16f, 1.f}, .vertices = vertices};
}
std::vector<webgpu::dlss::View> follow(std::vector<SceneView> views) {
  return views_to_follow(views, {608.f, 456.f}, {1920, 1080}, {1280, 720});
}
} // namespace

TEST(TemporalPlan, FollowsOneViewOrSeveralSideBySide) {
  using webgpu::dlss::Rect;
  const auto one = follow({scene_view(0, 0, 608, 456)});
  ASSERT_EQ(one.size(), 1u);
  EXPECT_EQ(one[0].picture, (Rect{0, 0, 1920, 1080}));
  EXPECT_EQ(one[0].guides, (Rect{0, 0, 1280, 720}));

  const auto two = follow({scene_view(0, 0, 608, 228), scene_view(0, 228, 608, 228)});
  ASSERT_EQ(two.size(), 2u);
  EXPECT_EQ(two[0].picture, (Rect{0, 0, 1920, 540}));
  EXPECT_EQ(two[1].picture, (Rect{0, 540, 1920, 540}));
  EXPECT_EQ(two[1].guides, (Rect{0, 360, 1280, 360}));

  const auto three = follow({scene_view(0, 0, 304, 228), scene_view(304, 0, 304, 228), scene_view(0, 228, 304, 228)});
  ASSERT_EQ(three.size(), 3u);
  EXPECT_EQ(three[1].picture, (Rect{960, 0, 960, 540}));
  EXPECT_EQ(three[2].guides, (Rect{0, 360, 640, 360}));
}

TEST(TemporalPlan, FollowsNoViewsThatShareTheirPixels) {
  EXPECT_TRUE(follow({}).empty());
  EXPECT_TRUE(follow({scene_view(0, 0, 608, 456), scene_view(400, 300, 100, 100)}).empty());
  // Reaches out of the picture.
  EXPECT_TRUE(follow({scene_view(0, 0, 640, 480)}).empty());
  // One view in two depth ranges: the camera most of it was drawn with.
  auto background = scene_view(0, 0, 608, 456, 10);
  background.area.znear = 0.5f;
  background.reset = true;
  const auto one = follow({background, scene_view(0, 0, 608, 456)});
  ASSERT_EQ(one.size(), 1u);
  EXPECT_FALSE(one[0].reset);
}
} // namespace aurora::gfx::temporal
