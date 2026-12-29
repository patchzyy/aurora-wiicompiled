#include "dlss.hpp"

namespace aurora::webgpu::dlss {
bool possible() noexcept { return false; }

bool installed(wgpu::BackendType, uint32_t) { return false; }

Outcome check(bool superResolution, bool frameGeneration) {
  return {
      .superResolution = superResolution ? Problem::NotSupported : Problem::None,
      .frameGeneration = frameGeneration ? Problem::NotSupported : Problem::None,
  };
}

Outcome configure(const Setup& setup) { return check(setup.mode != Mode::Off, setup.generatedFrames != 0); }

const Setup& active() noexcept {
  static constexpr Setup off;
  return off;
}

uint32_t max_generated_frames() noexcept { return 0; }

const wgpu::TextureView& view(Texture) noexcept {
  static const wgpu::TextureView none;
  return none;
}

void begin_access(uint32_t) {}
void end_access(uint32_t) {}
bool upscale(const SceneInfo&) { return false; }
bool generate(uint32_t, uint32_t, std::span<const View>, bool, uint64_t) { return false; }
bool generated_all() noexcept { return true; }
void shutdown() noexcept {}
bool in_process() noexcept { return false; }
} // namespace aurora::webgpu::dlss
