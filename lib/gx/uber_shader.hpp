#pragma once

#include "gx.hpp"
#include "shader_info.hpp"

#include <array>
#include <string>

namespace aurora::gx {
// one shader that reads the gx state of a draw from memory. it stands in for the draw's own shader until that
// one is compiled, and has to produce the same pixels.

// words of a draw's packed state. pushed to the storage buffer, found through DrawImmediateData::uberConfig.
constexpr u32 UberConfigWords = 144;
using UberConfig = std::array<u32, UberConfigWords>;
constexpr u32 NoUberConfig = UINT32_MAX;

// what has to be baked into the module because wgsl can't switch it at draw time
struct UberShaderKey {
  bool dualSource = false;
  bool dstAlphaReplace = false; // DstAlphaMode::Replace, never together with dualSource
  bool writesDepth = false; // from a z texture or ShaderConfig::remapsDepth
  LogicSource logicSource = LogicSource::Color;
  uint32_t normalAttachment = UINT32_MAX;

  bool operator==(const UberShaderKey&) const = default;
};

// `info` must be build_shader_info(config): it decides where the draw's uniform fields are.
UberConfig build_uber_config(const ShaderConfig& config, const ShaderInfo& info) noexcept;
std::string build_uber_shader_source(const UberShaderKey& key) noexcept;
// cached per key, safe to call from the pipeline workers
wgpu::ShaderModule build_uber_shader(const UberShaderKey& key) noexcept;
void clear_uber_shader_cache() noexcept;
} // namespace aurora::gx
