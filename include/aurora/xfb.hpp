#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace aurora::xfb {

inline constexpr std::size_t MaxCopies = 8;

// the producer needs to know which XFB will be reused before it queues the next copy
template <typename T>
auto slot_for(std::array<T, MaxCopies>& copies, uint32_t address) {
  auto slot = std::ranges::find(copies, address, &T::address);
  return slot == copies.end() ? copies.begin() : slot;
}

inline uint32_t y_scale_to_integer(float scale) noexcept {
  return scale > 0.f ? static_cast<uint32_t>(256.f / scale) & 0x1ffu : 256u;
}

constexpr uint16_t num_lines(uint16_t height, uint32_t scale) noexcept {
  if (!height || !scale) return height;
  uint32_t lines = (height - 1u) * 256u / scale + 1u;
  if (scale > 128u && scale < 256u) {
    while ((scale & 1u) == 0u) scale >>= 1;
    if (height % scale == 0u) ++lines;
  }
  return static_cast<uint16_t>(std::min(lines, 1024u));
}

} // namespace aurora::xfb
