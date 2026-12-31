#include <gtest/gtest.h>

#include "gfx/render_worker.hpp"
#include "internal.hpp"
#include "webgpu/gpu.hpp"
#include "window.hpp"

#include <SDL3/SDL_error.h>

#include <array>
#include <cstdlib>
#include <string>

namespace {
using namespace aurora;

class VulkanSurface : public ::testing::Test {
  const std::string cachePath = ::testing::TempDir();
  bool ready = false;

  void SetUp() override {
    g_config = {
        .appName = "vulkan_surface_test",
        .cachePath = cachePath.c_str(),
        .msaa = 1,
        .maxTextureAnisotropy = 16,
        .startHidden = true,
    };
    ready = window::initialize() && window::create_window(BACKEND_VULKAN) && webgpu::initialize(BACKEND_VULKAN, true);
    if (!ready) {
      // CI sets this so a missing driver or display cannot hide the test.
      ASSERT_EQ(std::getenv("AURORA_TEST_REQUIRE_VULKAN"), nullptr) << SDL_GetError();
      GTEST_SKIP() << "No Vulkan device or display";
    }
  }

  void TearDown() override {
    if (ready) {
      webgpu::shutdown();
      EXPECT_FALSE(webgpu::testing::has_area_pipeline());
      window::shutdown();
    }
    g_config = {};
  }
};

TEST_F(VulkanSurface, ReconfigureKeepsSurface) {
  // A window takes one live Vulkan surface, so rebuilding the swapchain must not make another.
  // Losing the device on the way aborts the test.
  wgpu::Surface surface = webgpu::g_surface;
  const auto size = window::get_window_size();
  webgpu::resize_swapchain(size.fb_width, size.fb_height, size.native_fb_width, size.native_fb_height, true);
  EXPECT_EQ(webgpu::g_surface.Get(), surface.Get());
  EXPECT_TRUE(webgpu::refresh_surface(false));
  EXPECT_EQ(webgpu::g_surface.Get(), surface.Get());
}

TEST_F(VulkanSurface, OnlyAreaSamplingCreatesTheAreaPipeline) {
  EXPECT_FALSE(webgpu::testing::has_area_pipeline());
  EXPECT_EQ(webgpu::get_resampler(), SAMPLER_BILINEAR);
  gfx::render_worker::initialize();
  gfx::render_worker::enqueue_work([] {
    // bilinear reads the dark center pair, area averages all four pixels.
    const auto source = webgpu::create_render_texture(4, 1, false);
    constexpr std::array<uint32_t, 4> pixels{0x00ffffff, 0, 0, 0x00ffffff};
    const wgpu::TexelCopyTextureInfo upload{.texture = source.texture};
    const wgpu::TexelCopyBufferLayout layout{.bytesPerRow = 16, .rowsPerImage = 1};
    webgpu::g_queue.WriteTexture(&upload, pixels.data(), sizeof(pixels), &layout, &source.size);

    const wgpu::BufferDescriptor descriptor{
        .usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead,
        .size = 12,
    };
    const auto readback = webgpu::g_device.CreateBuffer(&descriptor);
    const auto encoder = webgpu::g_device.CreateCommandEncoder();
    const auto sample = [&](uint64_t offset) {
      const auto& result = webgpu::resample_present_source(encoder, {.width = 1, .height = 1}, source);
      const wgpu::TexelCopyTextureInfo texture{.texture = result.texture};
      const wgpu::TexelCopyBufferInfo destination{
          .layout = {.offset = offset, .bytesPerRow = 256, .rowsPerImage = 1},
          .buffer = readback,
      };
      encoder.CopyTextureToBuffer(&texture, &destination, &result.size);
    };
    sample(0);
    EXPECT_FALSE(webgpu::testing::has_area_pipeline());
    webgpu::set_resampler(SAMPLER_AREA);
    sample(4);
    EXPECT_TRUE(webgpu::testing::has_area_pipeline());
    webgpu::set_resampler(SAMPLER_BILINEAR);
    sample(8);
    const auto commands = encoder.Finish();
    webgpu::g_queue.Submit(1, &commands);

    const auto future = readback.MapAsync(
        wgpu::MapMode::Read, 0, readback.GetSize(), wgpu::CallbackMode::WaitAnyOnly,
        [readback](wgpu::MapAsyncStatus status, wgpu::StringView) {
          ASSERT_EQ(status, wgpu::MapAsyncStatus::Success);
          const auto* bytes = static_cast<const uint8_t*>(readback.GetConstMappedRange());
          for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(bytes[i], 0);
            EXPECT_NEAR(bytes[i + 4], 127.5, 0.5);
            EXPECT_EQ(bytes[i + 8], 0);
            EXPECT_EQ(bytes[4 * i + 3], 255);
          }
          readback.Unmap();
        });
    EXPECT_EQ(webgpu::g_instance.WaitAny(future, 10'000'000'000), wgpu::WaitStatus::Success);
  });
  gfx::render_worker::shutdown();
}
} // namespace
