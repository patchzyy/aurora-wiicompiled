#pragma once

#include "types.hpp"
#include <dolphin/gx/GXAurora.h>

#include <chrono>
#include <vector>

namespace aurora::gfx::depth_peek {

// gives a caller that keeps asking at most 30 snapshots a second
struct SnapshotRequest {
  bool requested = false;
  std::chrono::steady_clock::time_point next;

  bool claim() noexcept;
};

void initialize();
void shutdown();

void request_snapshot() noexcept;
bool claim_snapshot() noexcept;
bool read_latest(uint16_t x, uint16_t y, uint32_t& z) noexcept;
void publish_immediate(uint32_t width, uint32_t height, const uint8_t* pixels);

// the rendered pixel a game's framebuffer pixel ends up at
Vec2<uint32_t> source_pixel(Vec2<uint32_t> pixel, wgpu::Extent3D sourceSize, Vec2<uint32_t> logicalSize,
                            AuroraViewportPolicy policy) noexcept;
void encode_frame_snapshot(const wgpu::CommandEncoder& cmd, const wgpu::TextureView& depthView,
                           wgpu::Extent3D sourceSize, uint32_t msaaSamples) noexcept;
bool encode_snapshot(const wgpu::CommandEncoder& cmd, const wgpu::TextureView& depthView,
	wgpu::Extent3D sourceSize, Vec2<uint32_t> logicalSize, AuroraViewportPolicy policy,
	uint32_t msaaSamples, const wgpu::Buffer& destination, uint64_t offset);
void after_submit() noexcept;

namespace testing {
bool snapshot_requested() noexcept;
void reset() noexcept;
void set_latest(uint32_t width, uint32_t height, const std::vector<uint32_t>& data);
} // namespace testing

} // namespace aurora::gfx::depth_peek
