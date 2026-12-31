#pragma once

#include "types.hpp"

namespace aurora::gfx {
inline constexpr bool UseTextureBuffer = true;
inline constexpr uint64_t BaseUniformBudget = 24u << 20;
inline constexpr uint64_t UniformBufferSize = 2 * BaseUniformBudget;
inline constexpr uint64_t VertexBufferSize = 8388608;   // 8 MiB
inline constexpr uint64_t IndexBufferSize = 4194304;    // 4 MiB
// two game frames end up in one when a game falls behind, donkey kong country returns fills 10 MiB then
inline constexpr uint64_t StorageBufferSize = 16777216; // 16 MiB
inline constexpr uint64_t DeviceStorageSize = 3 * StorageBufferSize;

namespace detail {
constexpr uint32_t next_storage_base(uint32_t base, uint32_t staged, uint32_t alignment) noexcept {
  const uint32_t next = AURORA_ALIGN(base + staged, alignment);
  return next + StorageBufferSize <= DeviceStorageSize ? next : 0;
}

struct Resources {
  wgpu::Buffer vertexBuffer;
  wgpu::Buffer uniformBuffer;
  wgpu::Buffer indexBuffer;
  wgpu::Buffer storageBuffer;
  wgpu::BindGroupLayout staticBindGroupLayout;
  wgpu::BindGroup staticBindGroup;
  wgpu::BindGroupLayout uniformBindGroupLayout;
  wgpu::BindGroup uniformBindGroup;
  wgpu::Limits limits;
  AuroraStats stats{};
};

Resources& resources() noexcept;
} // namespace detail
} // namespace aurora::gfx
