#include <gtest/gtest.h>

#include "internal.hpp"
#include "webgpu/gpu.hpp"
#include "window.hpp"

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_video.h>

#include <cstdlib>
#include <string>

namespace {
using namespace aurora;

bool is_headless_video_driver() {
  const char* driver = SDL_GetCurrentVideoDriver();
  return driver != nullptr && (SDL_strcmp(driver, "offscreen") == 0 || SDL_strcmp(driver, "dummy") == 0);
}

TEST(VulkanSurface, ReconfigureKeepsSurface) {
  const std::string cachePath = testing::TempDir();
  g_config = {
      .appName = "vulkan_surface_test",
      .cachePath = cachePath.c_str(),
      .msaa = 1,
      .maxTextureAnisotropy = 16,
      .startHidden = true,
  };
  if (!window::initialize() || !window::create_window(BACKEND_VULKAN) || !webgpu::initialize(BACKEND_VULKAN, true)) {
    // CI sets this so a missing driver or display cannot hide the test.
    ASSERT_EQ(std::getenv("AURORA_TEST_REQUIRE_VULKAN"), nullptr) << SDL_GetError();
    GTEST_SKIP() << "No Vulkan device or display";
  }

  if (is_headless_video_driver()) {
    // Headless video drivers have no native surface; verify the surfaceless contract instead.
    EXPECT_TRUE(webgpu::is_surfaceless());
    EXPECT_EQ(webgpu::g_surface.Get(), nullptr);
    EXPECT_NE(webgpu::g_frameBuffer.texture.Get(), nullptr);
    const auto size = window::get_window_size();
    webgpu::resize_swapchain(size.fb_width, size.fb_height, size.native_fb_width, size.native_fb_height, true);
    EXPECT_EQ(webgpu::g_surface.Get(), nullptr);
    EXPECT_TRUE(webgpu::refresh_surface(false));
    EXPECT_EQ(webgpu::g_surface.Get(), nullptr);
  } else {
    // A window takes one live Vulkan surface, so rebuilding the swapchain must not make another.
    // Losing the device on the way aborts the test.
    EXPECT_FALSE(webgpu::is_surfaceless());
    wgpu::Surface surface = webgpu::g_surface;
    ASSERT_NE(surface.Get(), nullptr);
    const auto size = window::get_window_size();
    webgpu::resize_swapchain(size.fb_width, size.fb_height, size.native_fb_width, size.native_fb_height, true);
    EXPECT_EQ(webgpu::g_surface.Get(), surface.Get());
    EXPECT_TRUE(webgpu::refresh_surface(false));
    EXPECT_EQ(webgpu::g_surface.Get(), surface.Get());
    surface = {};
  }

  webgpu::shutdown();
  window::shutdown();
}

TEST(VulkanSurface, HeadlessOffscreenSurfaceless) {
  const std::string cachePath = testing::TempDir();
  g_config = {
      .appName = "vulkan_surfaceless_test",
      .cachePath = cachePath.c_str(),
      .msaa = 1,
      .maxTextureAnisotropy = 16,
      .startHidden = true,
  };
  if (!window::initialize()) {
    GTEST_SKIP() << "Could not initialize SDL video: " << SDL_GetError();
  }
  if (!is_headless_video_driver()) {
    window::shutdown();
    GTEST_SKIP() << "Run with SDL_VIDEO_DRIVER=offscreen or dummy to exercise surfaceless Vulkan";
  }
  if (!window::create_window(BACKEND_VULKAN) || !webgpu::initialize(BACKEND_VULKAN, true)) {
    window::shutdown();
    ASSERT_EQ(std::getenv("AURORA_TEST_REQUIRE_VULKAN"), nullptr) << SDL_GetError();
    GTEST_SKIP() << "No Vulkan device available";
  }

  EXPECT_TRUE(webgpu::is_surfaceless());
  EXPECT_EQ(webgpu::g_surface.Get(), nullptr);
  EXPECT_NE(webgpu::g_frameBuffer.texture.Get(), nullptr);
  EXPECT_GT(webgpu::g_frameBuffer.size.width, 0u);
  EXPECT_GT(webgpu::g_frameBuffer.size.height, 0u);

  const auto size = window::get_window_size();
  webgpu::resize_swapchain(size.fb_width, size.fb_height, size.native_fb_width, size.native_fb_height, true);
  EXPECT_EQ(webgpu::g_surface.Get(), nullptr);
  EXPECT_TRUE(webgpu::refresh_surface(true));
  EXPECT_EQ(webgpu::g_surface.Get(), nullptr);

  webgpu::shutdown();
  window::shutdown();
}
} // namespace
