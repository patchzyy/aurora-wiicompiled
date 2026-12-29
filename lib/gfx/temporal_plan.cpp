#include "temporal.hpp"

#include <algorithm>
#include <cmath>

namespace aurora::gfx::temporal {
namespace dlss = webgpu::dlss;

namespace {
float render_ratio(dlss::Mode mode) noexcept {
  switch (mode) {
  case dlss::Mode::Quality:
    return 1.f / 1.5f;
  case dlss::Mode::Balanced:
    return 0.58f;
  case dlss::Mode::Performance:
    return 0.5f;
  case dlss::Mode::UltraPerformance:
    return 1.f / 3.f;
  case dlss::Mode::Off:
  case dlss::Mode::DLAA:
    break;
  }
  return 1.f;
}

uint32_t scaled(uint32_t value, float factor) noexcept {
  return std::max(1u, static_cast<uint32_t>(std::lround(static_cast<double>(value) * factor)));
}

// A framebuffer whose visible part has exactly the given size, so that nothing at its edges falls between two pixels.
Layer layer_for_visible(Vec2<uint32_t> visible, Vec2<uint32_t> efb, Vec2<uint32_t> visibleEfb) noexcept {
  const Vec2<float> scale{static_cast<float>(visible.x) / static_cast<float>(visibleEfb.x),
                          static_cast<float>(visible.y) / static_cast<float>(visibleEfb.y)};
  return {
      .target = {static_cast<uint32_t>(std::ceil(static_cast<float>(efb.x) * scale.x)),
                 static_cast<uint32_t>(std::ceil(static_cast<float>(efb.y) * scale.y))},
      .visible = visible,
      .scale = scale,
  };
}

float halton(uint32_t index, uint32_t base) noexcept {
  float fraction = 1.f;
  float result = 0.f;
  for (; index != 0; index /= base) {
    fraction /= static_cast<float>(base);
    result += fraction * static_cast<float>(index % base);
  }
  return result;
}
} // namespace

Plan make_plan(const PlanInput& input) noexcept {
  // NVIDIA's guide: this many offsets for each output pixel's worth of rendered pixels.
  constexpr float JitterPhasesAtFullSize = 8.f;
  Plan plan;
  if (input.mode != dlss::Mode::Off) {
    const float ratio = render_ratio(input.mode);
    const Vec2<uint32_t> render{scaled(input.picture.x, ratio), scaled(input.picture.y, ratio)};
    plan.output = layer_for_visible(input.picture, input.efb, input.visibleEfb);
    plan.scene = layer_for_visible(render, input.efb, input.visibleEfb);
    plan.setup.mode = input.mode;
    plan.setup.render = {render.x, render.y};
    plan.setup.output = {input.picture.x, input.picture.y};
    plan.setup.guides = plan.setup.render;
    const float upscale = static_cast<float>(input.picture.x) / static_cast<float>(render.x);
    plan.mipBias = -std::log2(upscale) - 1.f;
    plan.jitterPhases = static_cast<uint32_t>(std::ceil(JitterPhasesAtFullSize * upscale * upscale - 0.01f));
  } else {
    const Vec2<float> scale{static_cast<float>(input.framebuffer.x) / static_cast<float>(input.efb.x),
                            static_cast<float>(input.framebuffer.y) / static_cast<float>(input.efb.y)};
    plan.output = {
        .target = input.framebuffer,
        .visible = {scaled(input.visibleEfb.x, scale.x), scaled(input.visibleEfb.y, scale.y)},
        .scale = scale,
    };
    plan.scene = plan.output;
    // Depth and motion finer than the picture would only cost time.
    plan.setup.guides = {std::min(plan.scene.visible.x, input.picture.x),
                         std::min(plan.scene.visible.y, input.picture.y)};
  }
  if (input.generatedFrames != 0) {
    plan.setup.generatedFrames = input.generatedFrames;
    plan.setup.picture = {input.picture.x, input.picture.y};
  }
  return plan;
}

Vec2<float> jitter_offset(uint32_t index, uint32_t phases) noexcept {
  const uint32_t number = index % std::max(phases, 1u) + 1;
  return {halton(number, 2) - 0.5f, halton(number, 3) - 0.5f};
}

Viewport on_whole_pixels(const Viewport& view, EfbLayer layer) noexcept {
  const auto edge = [layer](float position) {
    constexpr float RoundingError = 1.f / 128.f;
    const float nearest = std::round(position);
    return layer == EfbLayer::Scene                       ? std::ceil(position - PixelMiddle)
           : std::abs(position - nearest) < RoundingError ? nearest
                                                          : position;
  };
  Viewport out = view;
  out.left = edge(view.left);
  out.top = edge(view.top);
  out.width = edge(view.left + view.width) - out.left;
  out.height = edge(view.top + view.height) - out.top;
  return out;
}

void GenerationBudget::note(bool keptUp) noexcept {
  // Late frames further apart than this are hitches, which fewer pictures would not prevent.
  constexpr uint32_t Apart = 30;
  constexpr uint32_t Tolerated = 2;
  constexpr uint32_t LongestPatience = 7200;
  if (!keptUp) {
    m_inTime = 0;
    if (++m_late > Tolerated) {
      m_late = 0;
      if (m_count > 1) {
        --m_count;
        if (m_trying) {
          m_patience = std::min(m_patience * 2, LongestPatience);
          m_trying = false;
        }
      }
    }
    return;
  }
  if (++m_inTime == Apart) {
    m_late = 0;
  }
  if (m_inTime < m_patience) {
    return;
  }
  m_inTime = 0;
  m_trying = m_count < m_wanted;
  if (m_trying) {
    ++m_count;
  } else {
    m_patience = FirstPatience;
  }
}

namespace {
bool same_area(const Viewport& a, const Viewport& b) noexcept {
  return a.left == b.left && a.top == b.top && a.width == b.width && a.height == b.height;
}

bool overlap(const Viewport& a, const Viewport& b) noexcept {
  return a.left < b.left + b.width && b.left < a.left + a.width && a.top < b.top + b.height && b.top < a.top + a.height;
}

// The part of a texture of `size` that shows `area` of a picture of `visible`.
dlss::Rect part_of(const Viewport& area, Vec2<float> visible, dlss::Size size) noexcept {
  const auto edge = [](float position, float length, uint32_t pixels) {
    const float edge = std::round(position / length * static_cast<float>(pixels));
    return static_cast<uint32_t>(std::clamp(edge, 0.f, static_cast<float>(pixels)));
  };
  dlss::Rect part{.x = edge(area.left, visible.x, size.width), .y = edge(area.top, visible.y, size.height)};
  part.width = edge(area.left + area.width, visible.x, size.width) - part.x;
  part.height = edge(area.top + area.height, visible.y, size.height) - part.y;
  return part;
}
} // namespace

std::vector<dlss::View> views_to_follow(std::span<const SceneView> views, Vec2<float> visible, dlss::Size picture,
                                        dlss::Size guides) {
  // Parts of one view can be drawn over different depth ranges, and a view that reaches out of the picture has another
  // camera than its visible part.
  std::vector<const SceneView*> distinct;
  for (const auto& view : views) {
    constexpr float Tolerance = 0.5f;
    if (view.area.left < -Tolerance || view.area.top < -Tolerance ||
        view.area.left + view.area.width > visible.x + Tolerance ||
        view.area.top + view.area.height > visible.y + Tolerance) {
      return {};
    }
    const auto known =
        std::ranges::find_if(distinct, [&](const SceneView* other) { return same_area(view.area, other->area); });
    if (known == distinct.end()) {
      distinct.push_back(&view);
    } else if ((*known)->vertices < view.vertices) {
      *known = &view;
    }
  }
  if (distinct.size() > dlss::MaxViews) {
    return {};
  }
  std::vector<dlss::View> followed;
  for (size_t i = 0; i < distinct.size(); ++i) {
    for (size_t k = 0; k < i; ++k) {
      if (overlap(distinct[i]->area, distinct[k]->area)) {
        return {};
      }
    }
    followed.push_back({
        .camera = distinct[i]->camera,
        .picture = part_of(distinct[i]->area, visible, picture),
        .guides = part_of(distinct[i]->area, visible, guides),
        .reset = distinct[i]->reset,
    });
    if (followed.back().picture.width == 0 || followed.back().picture.height == 0 ||
        followed.back().guides.width == 0 || followed.back().guides.height == 0) {
      return {};
    }
  }
  return followed;
}
} // namespace aurora::gfx::temporal
